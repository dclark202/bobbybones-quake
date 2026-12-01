# 2.4c: stationary Stage 1 stabilization from `2.4b` `policy_u23.pt` (`duel_gru_2_4c`)

**Follows `2.4b` (`#66`, Stage 1 peak `115-85 = 57.5%` at `u23` vs `2.2e` end; Stage 2 collapsed to `12.0%`):** `2.4b`'s postmortem ([POSTMORTEM.md](../2.4b/POSTMORTEM.md)) proved that all Stage 1 mechanisms worked cleanly (`via24` corridor bends, `LEGS_LOOK_FADE=1` wall-staring removal, `w24` weapon/sightline embedding, `H2_CPAY=1` full combat/survival pay on `head2`, and calibrated `readouts24` + `spaceread`), whereas Stage 2's simultaneous clean-slate amputations (`H2_HSCALE: 1 -> 0`, `LEGS_YAW: 1 -> 0`, `SFADE/CLEAN_FADE: 0 -> 1`) broke co-adapted target vetoes and strafe-jump yaw timing.

**Structural change (Rule 8 & Principle 1):** Resume directly from `2.4b`'s Stage 1 winner `keep/policy_u23.pt` (`161/161` tensors) + `keep/opt_u23.pt` with **zero ramps and zero Stage 2 surgeries**, holding every dial stationary at `policy_u23.pt`'s exact values (`0.0` `u0` logit shock) for 40 updates (`~4–6 h`) to consolidate `via24` pickups, `readouts24`, `spaceread`, and `wpn_med` before `2.5a`.

## The owner's page

| | |
|---|---|
| **Started from** | `2.4b` update 23 (`data/sim_runs/duel_gru_2_4b/keep/policy_u23.pt` + `opt_u23.pt`; `161/161` model tensors equal), on aim4. League: `2.2e`'s anchors, `2.2e`'s end (`anchor_22e.pt`), `2.4b`'s `u23` (`anchor_24b_u23.pt`), and `2.2e`'s last 8 `snap_*.pt` (`--pfsp 0`; zero post-Stage-2 `2.4b` snapshots). Controls: `2.2e`'s end (`control_22e.pt`) and `2.4b` `u23` (`control_24b_u23.pt`) |
| **The aim** | Stabilize and further polish `2.4b`'s `57.5%` Stage 1 checkpoint (`policy_u23.pt`) under stationary settings: deepen `via24` corridor pickup consistency, keep `>= 315 ups` travel speed (`LEGS_YAW=0.9, LEGS_LOOK_FADE=1.0`), strengthen `head2` (`H2_CPAY=1.0, H2_HSCALE=1.0`), and calibrate `readouts24` + `spaceread` cleanly without any Stage 2 representation shock |
| **Training** | Full games (65%), fight starts (20%), pro mid-game starts (15%) as `2.2e` / `2.4b`. `DMG_TAKEN_W = 0.9`, `WAY23 = 0` (`--intent-seek 0`), `RDRILL_P = 0`, `AUTO_HOP = 0`, `KEY_RATE = 12`, `WALK_NO_JUMP = 0`, `NOWAY_MAX = 1`, `WKEY_FREE = 1`, `--wpn-med-w 0.5 --wpn-med-lam 0.995` |
| **Pass mark** | Games won and lost at least level with `2.4b` `u23` and clearly above `2.2e`'s end (`> 50%`, targeting `>= 55–60%`); easy in-view pickups `>= 55%` (weapons lacked `>= 70%`) with `via.taken_per_bend >= 0.50` and macro `changes_min` steady (`~30–42/min`); travel speed `>= 315 ups`; `stuck at_target <= 2.0 s/min`. Any check `< 40%`: MAJOR, flagged at once |
| **Checks** | 200-game checks at updates **10, 20, 30, 40** and end against `2.2e`'s end, plus **40** (and end) against `2.4b` `u23`; checkpoints banked with optimizer at `u10, u20, u30, u40` and `policy_end_24c.pt` + `opt_end_24c.pt` |
| **Length** | `40` updates (`--max-updates 40`, cap `--minutes 360` = 6 hours) |

## Stationary Stage 1 configuration (`clock 0` to `clock 40`, zero ramps)

| Dial / Switch | Value (`u0 -> u40`) | Role (`policy_u23.pt` bit-for-bit match at `u0`) |
|---|---|---|
| `VIA_G` (`--via-g`) | `1.0` | `via24` learned corridor waypoint bends (`VIA24=1`, `VIA_BASE=-1.0`, `SMALL_W=1.5`, `NEAR23=0`) |
| `W24_IN` (`--w24-in`) | `1.0` | `w24` weapon/range, doorway emergence & `MH`/`RA` sightline features (`W24_FEAT=1`) |
| `LEGS_LOOK_FADE` (`--legs-look-fade`) | `1.0` | Zeroes `c2` wall-staring inputs (`xl[..., 61:63]`) into `legs` |
| `LEGS_YAW` (`--legs-yaw`) | `0.9` | Preserves `legs` strafe-jump air-turn yaw residual (`policy_u23.pt` `legs_yaw_g = 0.9`) |
| `H2_CPAY` (`--h2-cpay`) | `1.0` | Full survival + combat pay into `head2` + decomposed `h2vc` (`--value-parts 1`) |
| `LEV_G` (`--lev-g`) | `0.0` | Aggression lever off (`--lev-from 0`) |
| `H2_HSCALE` (`--h2-hscale`) | `1.0` | Keeps `hands`'s `pi` target vetoes (`-15` on idle/empty/hold targets) intact |
| `SFADE` | `0.0` | Keeps all `29` item-cooldown/memory columns in `hands` unfaded |
| `CLEAN_FADE` (`--clean-fade`) | `0.0` | Keeps all `83` legacy columns in `hands` unfaded |
| `READOUTS24_W`, `SPACE_W` | `1.0`, `1.0` | Silent `readouts24` (`--readouts24 1`) and `spaceread` (`--space-read 1`, `SPACE_TRUTH=1`) |
| `k_items`, `k_fight` | `1.15`, `1.15` | Rule 14 win-scale multipliers (`win_scale_24c.json`, `5.80x` items / `8.55x` fight) |

## Equilibrium, red team, research check & plain odds (rules 8, 9, 10, 13, 14)

- **Equilibrium & pathology check (Rule 8, 9, 14):** `PICK23=1` (`SMALL_W=1.5`), `WAY23=0` (`--intent-seek 0`), `DMG_TAKEN_W=0.9`, and `k_items = k_fight = 1.15` (`win / (items + fight) = 3.46x >= 1.0`, `JUDGE_ITEMS` `items_22b.json` `accepted=True`, Rule 14) carry over unchanged from `2.4b` Stage 1.
- **Rule 13 (logit norms & silent modules):** `via24` and `head2` logits carry `H2_L2` weight decay (`0.01`) and `> 40` Rule 13 flags in `ramp_24c.py`. `readouts24`, `spaceread`, and `--aux-heads place,near,fight` remain silent (`0` effect on actions).
- **Red team:**
  1. *Optimizer / clock continuity:* Resuming `opt_u23.pt` directly with `--resume` preserves `policy_u23.pt`'s exact Adam moments (`161/161` model tensors) while `start.ps1` writes `live.json` at `u23`'s exact dial values (`LEGS_YAW=0.9`, etc.), guaranteeing `0.0` `u0` logit shock.
  2. *League contamination risk:* Exclude all `2.4b` Stage 2/3 snapshots (`u43..u108`, where `H2_HSCALE=0` degraded play to `12%`); populate `snapshots/` strictly with `2.2e`'s anchors, `anchor_22e.pt`, `anchor_24b_u23.pt`, and `2.2e`'s last 8 `snap_*.pt`.
- **Research check (Rule 10):** Strictly perceived `nr_cbel` & `brain_bel`; zero pro behavioral targets (`HABIT_P=0`, `INTENT_TEACH_W=0`). Matches `MECHANICS.md` and `DUEL_STRATEGY.md` 1.1/1.3/1.5.
- **Plain odds:**
  - `u10–u40` checks stay clearly above `2.2e` end (`>= 53%`) and level or better vs `2.4b` `u23` (`>= 48%`): **85%**.
  - `via.taken_per_bend >= 0.50` and travel speed `>= 315 ups` held across all 40 updates: **90%**.
