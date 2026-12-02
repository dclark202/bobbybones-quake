# Run `2.4c` (`#67`) Postmortem & Causal Diagnosis

## 1. Executive Summary: Stationary Consolidation From `2.4b u23` Drifted Downward (`57.5% -> 48.0% -> 43.8%`)

`2.4c` (`duel_gru_2_4c`) started `11-30 09:11` from `2.4b`'s Stage 1 winner `keep/policy_u23.pt` + `opt_u23.pt` (`161/161` model tensors equal) with all dials held stationary (`VIA_G=1.0`, `W24_IN=1.0`, `LEGS_LOOK_FADE=1.0`, `LEGS_YAW=0.9`, `H2_CPAY=1.0`, `LEV_G=0.0`, `H2_HSCALE=1.0`, `SFADE=0.0`, `CLEAN_FADE=0.0`, `PICK23=1`, `SMALL_W=1.5`). Stopped by the owner at `11-30 12:26` at update `28` (`3 h 15`):

| Checkpoint | 200-Game Check vs `2.2e` End | Red Armor Share (Check) | Notes |
|---|---|---|---|
| `2.4b u23` (start) | **`115-85` (`57.5%`)** | `40.2% vs 37.4%` | `40-40 = 50.0%` on first 4 maps |
| `2.4c u10` | `96-104` (`48.0%`) | **`30.3% vs 43.9%` (FLAG)** | Red Armor deficit opened immediately |
| `2.4c u20` (8/10 maps at stop) | `70-90` (`43.8%`) | — | `28-52 = 35.0%` on first 4 maps |

---

## 2. Three Exact Root Causes (Proven From `metrics.jsonl` & `sim/duel_env.py`)

### Cause 1: `PICK23=1` + `SMALL_W=1.5` Recreated `2.2d`'s `+0.15` Weapon-Pickup Subsidy & Exempted Small Items From Decay
- In `sim/duel_env.py`, `PICK23=1` bypassed `BIG_PICK_SEQ` (`0.10, 0.06, 0.05` once per life) and routed **every** lacked weapon every life through `_pick23()`, paying `1.5 * 0.004 * 25 = +0.15` per lacked weapon with zero decay charge-back (recreating `2.2d`'s `+0.15` weapon-pickup failure) while exempting small health/armor pickups (`+5` bubbles/shards, `+25` HP) above 100 from `ITEM_DECAY` (`pt_bal` not incremented).
- By `u28`, `PICK23` paid **`+0.64/min` total** (`+0.42/min` from lacked weapons alone), systematically pulling `head2` off `MH`/`RA` toward minor weapon pads:
  - `MH` intent share: **`24.7% -> 19.4% -> 12.8%`**
  - `RA` intent share: **`25.6% -> 19.5%`**
  - `LG` intent share: **`13.5% -> 17.4%`**, `RG` intent share: **`1.3% -> 4.2%`**

### Cause 2: `H2_CPAY=1.0` (With `LEV_G=0.0`) Injected Non-Zero-Sum Combat Subsidy & High Variance Into `head2`
- Routing combat pay (`DMG_TAKEN_W=0.9`, creating a non-zero-sum `+0.0005/pt` mutual damage subsidy) into `head2` with `LEV_G=0.0` doubled item-branch return variance (`2.05x`: `flat_fight=7003` vs `flat_items=3502` in `h2vc`).
- `head2` increased `EN` chase share **`10x` (`0.7% -> 6.9%`)**, raising deaths/min from **`2.36 -> 2.54/min`** and trading away map/armor control.

### Cause 3: `via24`'s Short Horizon (`via_lam=0.995`) + `SMALL_W=1.5` Over-Chained Corridor Bends
- `via24` used `via_lam=0.995` (`~4.2 s` credit horizon vs `head2`'s `0.998` `~8.3–12.5 s`). Paired with `SMALL_W=1.5`'s inflated small-item/weapon payoff, `bend_draw_share` climbed from **`38.8%` (`2.4b u23`) -> `54.2%` (`2.4c u25`)**, chaining multiple bends per rotation and ceding contested `MH`/`RA` spawns.

---

## 3. What Succeeded & Handover to `2.4d`

- **Infrastructure & execution stability:** Zero crashes or stalls across `28` updates (`3 h 15`), `stuck at_target = 0.87 s/min`, both `u10` and `u20` behaviour panels **GREEN**, `value_parts` EV **`0.83` (`hands`) / `0.66` (`head2`)**, `readouts24` (`race_mh` AUC `0.91`, `danger_2s` AUC `0.91`), and `spaceread` (`thr` $R^2 = 0.80$).
- **Saved artifacts:** `keep/policy_end_24c.pt` + `opt_end_24c.pt` (update 28, kept by rule, not used) and `policy_u10/u20.pt` + optimizers.
- **Direct fixes for `2.4d`:** Start clean from `2.2e` end (`policy_end_22e.pt`) with `PICK24=1` (`BIG_PICK_SEQ=0.10,0.06,0.05` restored, `EZ_WPN_MINOR=10` for `SG/GL/PG`, `SMALL_W=1.0`, `ITEM_DECAY` `pt_bal` charge-back on small overstack), `--via-lam 0.998`, and Option A (`H2_CPAY=0.0, LEV_G=1.0`).
