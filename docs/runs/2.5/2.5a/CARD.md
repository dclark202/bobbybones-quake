# 2.5a (DRAFT — pending 2.4b results on 2026-11-30): tactical posture network (`strat25`), pairwise standoff/escape geometry, unseen focus aiming, and telescoping space potential

> **Status:** Updated 2026-11-30 morning after `2.4b` (`duel_gru_2_4b`, #66; see [POSTMORTEM.md](../../2.4/2.4b/POSTMORTEM.md)). `2.4b` Stage 1 (`via24` + `LEGS_LOOK_FADE=1` + `H2_CPAY=1` + `W24_IN=1`) succeeded strongly at **`u23` (`115-85 = 57.5%` vs `2.2e` end, easy pickups `39% -> 54.5%`, Red Armor `40.2% vs 37.4%`)**, whereas Stage 2's surgical removals (`H2_HSCALE: 1->0, LEGS_YAW: 1->0, SFADE/CLEAN_FADE: 0->1`) collapsed play to `12.0%`. `2.5a` therefore starts from **`keep/policy_u23.pt` + `opt_u23.pt`** (with `u33`'s calibrated `readouts24` transplanted at zero play effect), keeping `H2_HSCALE=1, LEGS_YAW=0.90, LEGS_LOOK_FADE=1, SFADE=0, CLEAN_FADE=0`.

**Goals set with the owner (2026-11-29):**
1. Shift Bobby from *"an item runner who brawls with LG when convenient"* to *"a survival-conscious fighter who uses items as stack fuel, zones spawns with doorway rockets, holds Rail sightlines, and refuses bad fights."*
2. Extend `2.4b` Stage 1's proven hierarchy (**persistent macro destination $g_t$** + **local trajectory modulation**) to combat and space: `head2 + hands` keeps answering *"which map item is my underlying anchor?"* while a separate tactical module (`sim/strat25.py`) reads calibrated readouts (`P(win fight)`, `danger`, `race_odds`, `24`-zone control) and chooses *how* to engage, zone, poke, or disengage relative to that anchor.
3. **Zero hardcoded rules, zero forced practice trips, zero static pro-demo spots** (`H1..H8` masked out directly).

## The owner's page

| | |
|---|---|
| **Started from** | `2.4b`'s Stage 1 peak checkpoint (`data/sim_runs/duel_gru_2_4b/keep/policy_u23.pt` + `opt_u23.pt`, **`115-85 = 57.5%` vs `2.2e` end**, `VIA_G=1, LEGS_LOOK_FADE=1, LEGS_YAW=0.90, H2_CPAY=1, W24_IN=1, H2_HSCALE=1, SFADE=0, CLEAN_FADE=0`, with `u33` calibrated `readouts24` transplanted), on aim4. League: `2.2e` anchors + `2.4b` `u23` as control + `2.2e`/`2.4b` clean snapshots (`--pfsp 0`). Control = `2.4b` `u23`; long-term control = `2.2e`'s end |
| **The aim** | Add `strat25` (5-posture tactical modulation over `head2`'s item anchor + pre-combat weapon prep + unseen doorway/pad focus vector for `hands`), retire static pro holds `H1..H8`, and turn on zero-sum telescoping space/denial potential $\Delta\Phi_{\text{space}}$ so zoning doorways with rockets, holding `>768 u` Rail lines, and disengaging when out-stacked pay at the moment space changes hands |
| **Training** | Full games (65%), fight starts (20%), pro mid-game starts (15%) as `2.4b`. `DMG_TAKEN_W = 0.9`, `VIA24 = 1`, `PICK23 = 1` |
| **Pass mark** | Games won and lost above `2.4b`'s end (target `>= 55%` in 200-game checks) and clearly above `2.2e`'s end; out-stacked death rate (`Cypher` `dies when out-stacked`) down from `2.2e`'s `0.48` toward pros' `0.30`; visible emergence of unseen doorway rocket zoning, `>768 u` Railgun usage, and standoff/disengage postures in state-conditioned telemetry (`strat25` picks `Disengage` when `P(win) < 0.35`, `Press` when `P(win) > 0.65`, `Standoff` before contested spawns). Any check under 40%: MAJOR, flagged at once |
| **Checks** | Update 1 telemetry verified; 200-game checks at updates `10, 20, 40, 60, 80, 100, ...` and end against `2.4b`'s end; `u80` and end also against `2.2e`'s end |
| **Length** | *TBD with owner after `2.4b` review* (default 12-16 hours, ~100-140 updates) |

---

## Architecture: Factored Macro Anchor (`head2`) $\times$ Tactical Posture (`strat25`)

Every failed strategy run from `1.7a` to `2.2c` shared at least one of three structural defects:
- **`2.2b`** treated fighting and item timing as **mutually exclusive destinations** ("drop Red Armor, execute a random-time, random-weapon fight script"), guaranteeing negative expected advantage (`-0.20`).
- **`2.0b`** fed 59 twitchy raw zone numbers directly into `head2` without standoff/cover nodes in the action space and while look was coupled to walk.
- **`2.2c`** paid flat bonuses for shooting near empty items (`+45%` unpressured spam) with only a 1-scalar "walk into enemy" lever.

`2.5a` uses the same mathematical decomposition validated by `via24` in `2.4b` — **keep the macro resource anchor $g_t$ invariant in `head2`, and modulate the tactical trajectory, sightline posture, and unseen focus point on the way to $g_t$ via `strat25`:**

### 1. Retire Static Pro Coordinates (`H1..H8`) in `head2`
- Choices `9..16` (`H1..H8` from `sim/pro_holds/`) and raw `8` (`EN`) are faded/masked out of `head2` (`H2_LEGACY_SHUT: 0 -> 1` over `u0 -> 20`), leaving `head2` strictly as the **7-item resource anchor chooser** (`MH, RA, RL, RG, LG, YA1, YA2`), while `via24` continues handling `<= 0.75 s` local corridor pickups along the path.

### 2. New Feedforward Tactical Module `sim/strat25.py` (`0.20 s` tick, ~32k weights, zero new GRUs)
- **Inputs (~96 detached calibrated features — Principle 4):**
  1. `readouts24` (`9` calibrated probabilities/expectations from `2.4b`: `fight_win_8s`, `fight_die_8s`, `danger_2s`, `danger_5s`, `race_mh_10s`, `race_ra_10s`, `net_dmg_2s`, `net_dmg_5s`, `win_it_8s`).
  2. `spaceread` (`27` calibrated spatial numbers: `thr` on me, `put` on enemy, `agg` map control, `z0..z23` zone scores).
  3. Perceived state & candidate geometry (`~60`: own HP/armor/weapons/ammo, `tracker` enemy stack & 2 s zone forecast, held item anchor $g_t$ + its timer, and the pairwise sightline/cover kernel values $K$ of the candidate postures below).
- **Three Small Output Heads (`MLP 96 -> 128 -> 128`):**
  1. **`posture_logits` (`5` postures, sampled with posture-ID held noise per macro trip, `STRAT_G: 0 -> 1` over `u0 -> 20`):**
     - **`0: Direct` (logit `0.0`, probability `1.0` at `u0`):** Standard shortest-path route to $g_t$ (with `via24` micro-bends).
     - **`1: Standoff / Zone Anchor $g_t$:** Routes to the nearby graph node $x^*(g_t, w_{\text{me}})$ maximizing the pro-calibrated weapon-sightline & cover kernel $K(x, x_{g_t}, w_{\text{me}})$ — clear line-of-sight to $g_t$ or its entry doorway, `< 0.5 s` to cover (`cov < 0.5 s`), at optimal range for his weapon (`800–1400 u` for Rail; elevated `< 500 u` for Rockets). Automatically releases to `Direct` if $g_t$ is up and uncontested, or whenever `strat25` re-scores `Direct` higher.
     - **`2: Standoff / Poke Enemy:** Routes to the `< 0.5 s`-cover sightline node with highest weapon-edge $K(x, \hat{x}_{\text{enemy}, 2\text{s}}, w_{\text{me}})$ overlooking the enemy's predicted 2 s approach corridor (*"damage him at his known pickup times and leave"*).
     - **`3: Press / Hunt Enemy:** Commits along the intercept path to $\hat{x}_{\text{enemy}}$ when `P(win fight)` is high (finishing weak/out-positioned opponents).
     - **`4: Disengage / Break LOS:** Routes to the local node minimizing enemy threat $K(x, \hat{x}_{\text{enemy}})$ (`< 0.5 s` behind cover, maximizing enemy pursuit time) when `P(win fight)` is low or `danger_2s` is high.
  2. **`wpn_prep` (`10` logits added to `Head 6` weapon switch *only when enemy is unseen*, L2-regularized per Rule 13):**
     - Allows `strat25` to draw Railgun before arriving at a `1000 u` standoff balcony or Rocket Launcher before pre-firing a contested doorway, vanishing to `0.0` the instant `visible == True` so reactive sight-combat stays 100% in `hands`.
  3. **`strat_v` (`3` decomposed critic scalars `v_combat_space`, `v_items`, `v_win`):**
     - Trains `strat25` with PPO (`lam = 0.996`, ~6 s tactical horizon) on `items + combat + space_potential + 1.15 * win`.

### 3. Unseen Focus Vector into `hands` (`focus_emb: Linear(6 -> 256, bias=False)` at zero)
- Whenever `posture in {1, 2, 4}` and **no enemy is visible**, `duel_env` passes `[active, sin(Δyaw), cos(Δyaw), clip(Δyaw/30,-1,1), clip(Δpitch/15,-1,1), has_LOS]` pointing at:
  - For `1 (Zone Anchor)`: the approach doorway to $g_t$ along `brain_bel`'s path (or $g_t$'s pad if belief is stale),
  - For `2 (Poke Enemy)`: the 2 s predicted emergence doorway of the enemy,
  - For `4 (Disengage)`: the pursuit doorway behind him so he retreats *backward* (`S`/`A`/`D`) while keeping his crosshair aimed at the corner the chaser would round!
- The instant `visible == True`, `active = 0` (`hands`'s exact crosshair-error features take over seamlessly).

### 4. Zero-Sum Telescoping Space & Denial Potential ($\Delta\Phi_{\text{space}}$)
- Define bounded zero-sum state potential $\Phi(s) \in [-1, 1]$ from the pairwise weapon-threat & cover kernel $K$ ([SPACE.md](../../../design/SPACE.md) passes 4–8, calibrated on physical weapon lethality by distance & LOS):
  $$\Phi(s) = w_{\text{enemy}} \cdot \text{Edge}(x_{\text{me}}, x_{\text{him}}, w_{\text{me}}, w_{\text{him}}) + \sum_{k \in \{\text{MH, RA}\}} \omega_k(\text{timer}_k) \cdot \text{SightEdge}_k(x_{\text{me}}, x_{\text{him}}, w_{\text{me}}, w_{\text{him}})$$
  where $\omega_k(\text{timer}_k)$ peaks in the `0–8 s` window before item $k$ spawns.
- Add **only the telescoping temporal difference** $r_{\text{space}, t} = \text{SPACE\_POT\_W} \cdot (\gamma \Phi(s_{t+1}) - \Phi(s_t))$ (`SPACE_POT_W: 0 -> c` over `u20 -> 50`, zero-sum across the two seats).
- **Why it cannot be farmed:** Around any closed state loop $s_0 \to \dots \to s_0$, $\sum (\gamma \Phi(s_{t+1}) - \Phi(s_t)) \approx 0$. Camping an empty spot or firing rockets into empty rooms yields `0` net return; forcing the enemy off a doorway with splash or taking a dominant `1000 u` Rail line before Red spawns pays on the exact frame positional edge changes hands.

---

## Proposed Two-Stage Schedule

| Stage | Updates | What opens |
|---|---|---|
| **u0** | `0` | Exact `0.0` logit identity to `2.4b` end (`STRAT_G=0, FOCUS_IN=0, SPACE_POT_W=0, H2_LEGACY_SHUT=0`) |
| **Stage 1** | `0 -> 20` (hold `20 -> 40`) | `STRAT_G: 0 -> 1` (5 postures + unseen `wpn_prep`), `FOCUS_IN: 0 -> 1` (unseen focus bearing in `hands`), `H2_LEGACY_SHUT: 0 -> 1` (`H1..H8` retired). `strat25` learns initially on pure `items + combat + 1.15 * win` pay; banked at `u40` |
| **Stage 2** | `40 -> 65` (hold `65 -> end`) | `SPACE_POT_W: 0 -> c` opens telescoping sightline/denial potential $\Delta\Phi_{\text{space}}$ (`c` set from `2.4b` rollout std so $|\Delta\Phi|$ is `~20-25%` of combat pay and strictly below `1.15 * win_part` per Rule 14) |

---

## AlphaStar & Pluto Alignment, Red Team & Research Check (rules 8, 9, 10, 13, 14)

- **From Pluto & AlphaStar (`CLAUDE.md` goals):**
  - *Pluto:* Separates posterior belief & calibrated outcome estimation (`readouts24` + `spaceread`, frozen/detached) from tactical policy optimization.
  - *AlphaStar:* Factored decision space (`head2` item anchor $\times$ `strat25` tactical posture + spatial focus pointer) and per-stream value decomposition (`v_combat_space, v_items, v_win`).
  - *Where we differ:* Zero supervised imitation of human actions (Rule 10); static pro hold spots `H1..H8` are removed completely.
- **Equilibrium & pathology check:**
  - Every reward term (`PICK23`, `combat` save the `0.9` `DMG_TAKEN_W` anti-passivity drift, `JUDGE_ITEMS`, and $\Delta\Phi_{\text{space}}$) is bounded and zero-sum; telescoping $\Delta\Phi_{\text{space}}$ cannot alter optimal game-winning equilibria or be farmed by looping/camping.
  - Rule 13: `posture_logits` and `wpn_prep` carry `H2_L2` weight decay from `u0` and `> 40` max-abs flags.
  - Rule 14: `k_items, k_fight >= 1.15` re-verified against `flat_combat + |ΔΦ_space|` before start so scaled `JUDGE_ITEMS` win pay stays strictly above flat pay.
- **Red team & open decisions for 2026-11-30 review:**
  1. *Symmetric opponent exploration (`--pfsp 0` vs `15%` angle-holder exploiter seats in `2.5b`):* Start `2.5a` in pure self-play + league first to see how much standoff Rail and doorway spam emerges from `strat25` + $\Delta\Phi_{\text{space}}$ alone; keep `holder` exploiter seats (`SPACE.md` Use C) in reserve for `2.5b` if symmetric copies still under-punish corridor rushing.
  2. *Keep `readouts24` + `spaceread` weights updating online in `2.5a` (detached):* Recommended **yes** (`READOUTS24_W=1, SPACE_W=1`), because as `2.5a`'s play shifts toward standoff/zoning, keeping the detached readouts adapting online prevents distribution shift in `P(win fight)` and `danger_2s`.
- **Research check (`docs/research/README.md`):**
  1. *The game (`MECHANICS.md` 1-6, 7):* Weapon range cutoffs (LG `768 u`, Rail infinite hitscan `80` dmg / `1.5 s`, RL `1000 ups` splash `120` u) and `0.425 s` switch time match Quake Live.
  2. *What wins (`DUEL_STRATEGY.md` 1.1, 1.5, 1.10; `PRO_INTERVIEWS.md` 4):* Directly implements *"make fights uneven first"*, *"out of control: damage him at his known pickup times and leave"*, and *"spam doorways/items at predictable arrivals"*.
  3. *The player's view:* `strat25` and `focus_emb` read only perceived/believed quantities (`readouts24`, `spaceread`, `brain_bel`, `ahead`); truth positions enter only inside hindsight labels and the reward potential $\Phi(s)$ (training only, never in `.npz` export).
  4. *In and out of control:* `Press` and `Zone Anchor` serve the in-control player locking down Mega/Red; `Poke Enemy` and `Disengage` serve the out-of-control player chipping safely and surviving (`dies when out-stacked` tracked by `Cypher` panel).
  5. *Self-play equilibrium:* Above; telescoping potential prevents spawn/pad camping.
  6. *Bot precedent (`BOTS.md` 0, 13):* Follows Arnold/UNREAL (features as prediction targets first), HIRO/AlphaStar (factored hierarchical modulation), OpenAI Five/JueWu (decomposed value heads).
  7. *Rule 10:* Zero pro behavioral targets; `H1..H8` pro spots retired.
