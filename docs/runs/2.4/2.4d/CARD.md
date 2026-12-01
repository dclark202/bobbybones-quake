# 2.4d: Clean Stage 1 from `2.2e` End with `PICK24=1`, `--via-lam 0.998`, and Option A (`H2_CPAY=0, LEV_G=1`) (`duel_gru_2_4d`)

**Follows `2.4c` (`#67`, [POSTMORTEM.md](../2.4c/POSTMORTEM.md)):** `2.4c` drifted from `57.5%` (`2.4b u23`) -> `48.0%` (`u10`) -> `43.8%` (`u20`, `70-90` across 8/10 maps) due to three proven causes: (1) `PICK23=1, SMALL_W=1.5` disabled `BIG_PICK_SEQ` and paid `+0.15` on every lacked weapon every life with zero decay charge-back on small overstack, pulling `head2` off `MH`/`RA`; (2) `H2_CPAY=1.0, LEV_G=0.0` injected non-zero-sum `DMG_TAKEN_W=0.9` combat subsidy (`2.05x` variance) into `head2`, raising `EN` chase `10x` (`0.7% -> 6.9%`); and (3) `via_lam=0.995` + `SMALL_W=1.5` drove `bend_draw_share` to `54.2%`.

**Structural change (Rule 8 & Principle 1):** Start clean from `2.2e` end (`policy_end_22e.pt` + `opt_end_22e.pt`, `143/143` tensors equal) with exact `0.0` `u0` logit shock, open Stage 1 gently over `u0 -> u15` (`VIA_G, W24_IN, LEGS_LOOK_FADE: 0 -> 1`, `LEGS_YAW: 1 -> 0.9`), and hold stationary for `35` updates (`u15 -> u50`, **no Stage 2**) under the three direct fixes: `PICK24=1` (`SMALL_W=1.0`, `BIG_PICK_SEQ=0.10,0.06,0.05` restored, `EZ_WPN_MINOR=10`, small overstack `pt_bal` decay charge-back), `--via-lam 0.998`, and Option A (`H2_CPAY=0.0, LEV_G=1.0`).

## The owner's page

| | |
|---|---|
| **Started from** | `2.2e` end (`data/sim_runs/duel_gru_2_2e/keep/policy_end_22e.pt` + `opt_end_22e.pt`; `143/143` model tensors equal), on aim4. League: `2.2e`'s `anchor_*.pt`, `anchor_22e.pt` (`policy_end_22e.pt`), and `2.2e`'s last 8 `snap_*.pt` (`--pfsp 0`). Controls: `2.2e` end (`control_22e.pt`) and `2.1d` end (`control_21d.pt`) |
| **The aim** | Recover and surpass `2.4b` Stage 1 (`57.5%`) cleanly from `2.2e` end without weapon-subsidy or combat-variance drift: keep `head2` locked on `MH + RA` (`LEV_G=1.0, H2_CPAY=0.0`), capture corridor pickups cleanly (`via24` with `PICK24=1, SMALL_W=1.0, --via-lam 0.998`), eliminate wall-staring (`LEGS_LOOK_FADE=1, LEGS_YAW=0.9`), and consolidate `readouts24` + `spaceread` |
| **Training** | Full games (65%), fight starts (20%), pro mid-game starts (15%) as `2.2e`. `DMG_TAKEN_W=0.9`, `WAY23=0` (`--intent-seek 0`), `RDRILL_P=0`, `AUTO_HOP=0`, `KEY_RATE=12`, `WALK_NO_JUMP=0`, `NOWAY_MAX=1`, `WKEY_FREE=1`, `--wpn-med-w 0.5 --wpn-med-lam 0.995` |
| **Pass mark** | **Win rate** clearly above `2.2e` end (`>= 55%`) across `u20–u50` and level or better vs `2.1d` end (`u50`); Red Armor share `>= 40%` (no deficit); `MH + RA` macro intent share preserved (`~45–50%+`); easy in-view pickups `>= 50%` with `via.taken_per_bend >= 0.50` and `bend_draw_share` controlled (`~35–45%`); travel speed `>= 315 ups`; `stuck at_target <= 2.0 s/min`. Any check `< 40%`: MAJOR, flagged at once |
| **Checks** | 200-game checks at updates **10, 20, 30, 40, 50** and end vs `2.2e` end (`control_22e.pt`), plus **50** and end vs `2.1d` end (`control_21d.pt`); `CHECK_END=1`, `CHECK_CYPHER=1`. Checkpoints banked with optimizer at `u10, u15, u20, u30, u40, u50` + `keep/policy_end_24d.pt` + `opt_end_24d.pt` |
| **Length** | `50` updates max (`--max-updates 50 --minutes 420` = 7 h cap) |

## Schedule (`u0 -> u50`, no Stage 2)

| Dial / Switch | `u0` | `u15 -> u50` | Role |
|---|---|---|---|
| `VIA_G` (`--via-g`) | `0.0` | `1.0` (`u0 -> u15`) | `via24` learned corridor bends (`VIA24=1`, `VIA_BASE=-1.0`, `--via-lam 0.998`, `NEAR23=0`) |
| `W24_IN` (`--w24-in`) | `0.0` | `1.0` (`u0 -> u15`) | `w24` weapon/range, doorway emergence & `MH`/`RA` sightline features (`W24_FEAT=1`) |
| `LEGS_LOOK_FADE` (`--legs-look-fade`) | `0.0` | `1.0` (`u0 -> u15`) | Zeroes `c2` wall-staring inputs (`xl[..., 61:63]`) into `legs` |
| `LEGS_YAW` (`--legs-yaw`) | `1.0` | `0.9` (`u0 -> u15`) | Preserves `legs` strafe-jump air-turn yaw residual (`~321 ups`) |
| `H2_CPAY` (`--h2-cpay`) | `0.0` | `0.0` (held) | **Option A:** Combat pay stays off `head2` (`--value-parts 1` still decomposes `hands`/`head2`) |
| `LEV_G` (`--lev-g`) | `1.0` | `1.0` (held) | **Option A:** Aggression lever stays active from `u0` (`--lev-from 0`) |
| `H2_HSCALE` (`--h2-hscale`) | `1.0` | `1.0` (held) | Preserves `hands`'s `pi` pad-availability vetoes intact (no Stage 2) |
| `SFADE`, `CLEAN_FADE` | `0.0`, `0.0` | `0.0`, `0.0` (held) | Keeps all `hands` item-memory and legacy columns unfaded (no Stage 2) |
| `PICK23`, `PICK24`, `SMALL_W` | `1`, `1`, `1.0` | `1`, `1`, `1.0` | `BIG_PICK_SEQ=0.10,0.06,0.05` on `RL/LG/RG`; `EZ_WPN_MINOR=10` (`0.04`) on `SG/GL/PG`; small `>100` `pt_bal` decay charge-back |
| `READOUTS24_W`, `SPACE_W` | `1.0`, `1.0` | `1.0`, `1.0` | Silent `readouts24` (`--readouts24 1`) and `spaceread` (`--space-read 1`, `SPACE_TRUTH=1`) |
| `k_items`, `k_fight` | `1.15`, `1.15` | `1.15`, `1.15` | Rule 14 win-scale multipliers (`win_scale_24d.json`, `5.80x` items / `8.55x` fight) |

## Equilibrium, red team, research check & plain odds (rules 8, 9, 10, 13, 14)

- **Equilibrium & pathology check (Rule 8, 9, 14):** `PICK24=1` eliminates `2.4c`'s `+0.15` per-life big-weapon subsidy and small-overstack decay exemption (`pt_bal` charged back at `ITEM_DECAY=0.002`). `H2_CPAY=0.0, LEV_G=1.0` prevents `DMG_TAKEN_W=0.9` mutual damage subsidy from polluting `head2`. `k_items = k_fight = 1.15` (`win / (items + fight) = 3.46x >= 1.0`, `items_22b.json` `accepted=True`, Rule 14).
- **Rule 13 (logit norms & silent modules):** `via24` and `head2` carry `H2_L2` (`0.01`) and `> 40` Rule 13 flags in `ramp_24d.py`. `readouts24`, `spaceread`, and `--aux-heads place,near,fight` remain silent (`0` effect on actions).
- **Red team:**
  1. *Zero-shock `u0` identity:* Starting from `policy_end_22e.pt` with `VIA_G=0, W24_IN=0, LEGS_LOOK_FADE=0, LEGS_YAW=1, H2_CPAY=0, LEV_G=1, H2_HSCALE=1, SFADE=0, CLEAN_FADE=0` produces `0.0e+00` logit diff and `0` action diffs at `u0`.
  2. *Intent share & bend rate watch:* `ramp_24d.py` logs `intent.share` (`MH, RA, MH+RA, LG, RG, EN`) every update alongside `via24.bend_draw_share` so any drift off `MH/RA` is visible immediately.
- **Research check (Rule 10):** Strictly perceived `nr_cbel` & `brain_bel`; zero pro behavioral targets (`HABIT_P=0`, `INTENT_TEACH_W=0`).
- **Plain odds:**
  - `u10–u50` checks beat `2.2e` end (`>= 55%`) without Red Armor deficits: **80%**.
  - `MH + RA` intent share stays `>= 45%` and `via.taken_per_bend >= 0.50` with `>= 315 ups` speed: **85%**.
