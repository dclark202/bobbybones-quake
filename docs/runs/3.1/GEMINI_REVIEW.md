# 3.1 Meld & Long-Term Strategy Review (Gemini)

**Reviewed:** 2026-12-09 against `CLAUDE.md`, `STATE.md`, `WORKLOG.csv` (`W-001`–`W-078`), `BACKLOG.md`, `DEVIATIONS.md`, `SPEC.md`, `docs/BRIEF_3.1.md`, `docs/design/{MELD,MELD_FROM_3.0D,STRATEGY_PLAN,FIGHT_PLAN,GAME,WHERE}.md`, `docs/research/{MECHANICS,DUEL_STRATEGY,PRO_INTERVIEWS,BOTS,AIM}.md`, 3.0d's end-comparison records (`docs/runs/3.0d/end_compare/own_hands/check.{json,log}`), and the live code paths in `teacher/` and `game/`.

---

## Executive Verdict

3.0d succeeded at its exact job: giving the target chooser direct combat reward and a real navigation path to the enemy took the bot from a passive item-walker (`3.8%` enemy target share) to an active hunter when stacked (`11.8%` overall, `18.4%` when ahead, `85.5%` / `171–29` win rate against `3.0c`'s end). That makes `3.0d`'s end save a viable teacher for `3.1`.

However, reading `3.0d`'s 200-game end check alongside the `teacher/` and `game/` code paths shows why **fixing the Frankenstein network (Prong 1)** and **building for deep combat and game-state strategy (Prong 2)** must be designed as one unified blueprint right now:

1. **Today's 3.0d teacher is a stack-gated Lightning Gun rusher, not yet a tactical duelist.** Across 200 full games (`3,997` frags), **`93.53%` of 3.0d's frags come from the Lightning Gun** (`153.6` shots/min), **`4.02%` from the Rocket Launcher** (`1.38` shots/min—down `46%` from `3.0c`), and **`0.08%` from the Railgun** (`0.02` shots/min—one rail shot every 50 minutes of play, despite owning Railgun `14.5%` of the time overall and `45.4%` on Aerowalk). He uses Grenade Launcher `0.00` times/min, crouches `0.00%` of frames, and walks silently `0.02%` of frames.
2. **This combat monoculture is caused by four structural bottlenecks—not missing reward hacks.** (`RAIL_FAR_PAY = 0.20`, a massive `+0.20` bonus per long rail hit worth `50%` of a frag's damage pay, is *already* active in `settings/game.toml:230` and still produced `0.02` shots/min.) The real bottlenecks are:
   - **Shortest-path point goals:** Every goal tells the body to run the shortest path directly onto an item pad or directly into the enemy's coordinates—forcing `< 768`-unit open-floor engagements where `120`-damage/s continuous Lightning Gun physics strictly beats `1.5`-second-reload Railgun and dodgable rockets.
   - **Sensory weapon-gating Catch-22 (`game/game_inputs_belief.py:16`, `game/inputs_groups.py:193, 264`):** All `36` projectile, floor-splash, corner-lip, and grenade-arc inputs read **`0.0`** unless Rocket Launcher or Grenade Launcher is *already* in hand. Holding Lightning Gun `82%` of the time makes the bot blind to rocket and grenade opportunities until *after* paying a `425 ms` (`17`-frame) weapon-swap blackout.
   - **Dead Head-to-Hands tactical channel & uncoupled weapon swaps:** In the teacher's checkpoint, `head2.gate = 0` and `head2.wadd = 0`, meaning the `33,088`-weight plan vector and `11,786`-weight weapon bias from the strategy head to the hands are completely dead in code. Weapon switching at 40 Hz is uncoupled from strategic posture and frame-level cover movement.
   - **No relational geometry, persistent event memory, or opponent punishment:** The head sees flat vector summaries rather than spatial relationships between items, zones, and sightlines; memory has no explicit match-event lookup or persistent opponent-habit state; and self-play against another noisy LG rusher never punishes open-floor rushing.
3. **The 3.1 meld can accommodate the entire long-term strategy architecture with zero future melds—if we build four clean structural hooks into the student on Day 1:**
   - **A Typed Entity Table + 64-Event Perceived Match Ring** replacing the 907-column flat input vector.
   - **A Relational Entity Transformer + Dual Pointer (`What` objective + `Where` spatial anchor) + Direct Tactical Intent (`z_head`)** in the `1024`-unit `Head` (with `Where` gated to `"at the What itself"` during 3.1 and unmasked over the map's `<= 24` zones in 3.2 without weight surgery).
   - **Split Tactical (`384`) + Persistent Opponent-Habit (`128`) state** in the `512`-unit truth-only `Brain`, supervising engagement-outcome, node-arrival, and opponent-tendency forecasts.
   - **Full frame-level causal conditioning (`Body[54] -> Weapon[10] -> Aim[61,35] -> Fire[2]`)** in the `512`-unit `Hands`, paired with always-on weapon affordance inputs whenever a weapon is owned.

---

## Part I: Report on the 3.1 Student Model Architecture as It Currently Stands

### 1.1 Current Repository Status & What the Meld Replaces

**No student model code exists yet.** Per `STATE.md` and `docs/design/WHERE.md`, `main` currently holds `game/` (the unified simulator and `907` declared inputs) and `teacher/` (the sealed 3.0c/3.0d network and carried trainer, scheduled for complete deletion after 3.1). Under `STATE.md`, no student code is written until the design pages for `brain`, `head`, `hands`, and `critic` are approved.

The **meld** (behavioral distillation onto a fresh architecture while playing on-policy games) exists to retire the teacher's accumulated "Frankenstein" stack. Reading `teacher/torch_policy.py`, `teacher/head2_torch.py`, `teacher/slowplan.py`, `teacher/fightnet.py`, `teacher/legs_unify.py`, and `teacher/train/move_aim.py` shows what currently runs on every teacher seat:

| Subsystem in `teacher/` | Code Reality (`3,885,478` base weights + `MoveAim`) | Why It Must Be Retired at 3.1 |
|---|---|---|
| **Target choice (`5 Hz`)** | Sum of **four** parts trained apart: `hands` 17 target logits + `head2` (`256` GRU) 17 logits + `slowplan` (`2 * log(p_2s)`, pulling *against* rare choices by down to `-9.2`) + `fight22` lever (`1146 -> 256 -> 256 -> 3` MLP adding 1 scalar to `"the enemy"`). | Parts have separate advantages, separate weight decays, and **6 separate Adam optimizers** (`main`, `lever`, `slowplan`, `tracker`, `control`, `win_value`), routinely pulling opposite ways. |
| **Target commitment** | **Held Gumbel draw** (`argmax(log_softmax(L) + G_trip)` with `G_trip` drawn once per trip) layered on top of simulator `INTENT_HOLD = 8.0 s`. | Produced `75–90` trips/min with `87–91%` abandoned in 3.0b/3.0c (`71.1` target changes/min in contact in 3.0d) and corrupted PPO probability ratios across correlated ticks. |
| **Head-to-Hands communication** | `head2.gate == 0.0` and `head2.wadd == 0.0` (`teacher/head2_torch.py:206`, `data/reads/teacher_trainer_and_pay.md`). | `plan_out`/`plan_in` (`33,088` weights) and `winp`/`wsc` (`11,786` weights) are **100% dead**. The strategy head sends zero tactical or weapon context to the hands—only a discrete destination index. |
| **Movement & combat coupling** | `hands` (`512` GRU) + bolted `legs` MLP (`66 -> 256 -> 256 -> 17` on a second pathfinder `NavField`, adding `legs_door` to GRU input and `39.5` RMS logit push in contact!) + bolted 3.0d `MoveAim` (`64 / 64 / 32` residual heads with `0.01` L2 penalty). | Two separate pathfinders; `legs` actively pushes the player along navigation waypoints *during* firefights; `Body`, `Aim`, and `Fire` are only coupled through a small penalty-constrained side patch. |
| **Brain & forecasts** | `belief` (`256` GRU at 5 Hz on first `684` flat inputs) + separate detached MLPs `track` (`27`), `trackz` (`28`), `ahead` (`42`), `control` (`4`), `head2.trk` (`18`), plus `btoken` (`69` numpy features). | Fragmented across five readout modules; cannot read variable-length game-event histories; reads target-dependent columns (`intention`) inside its `684`-column prefix. |
| **Value estimation** | `hands.v` (all pay), `hands.v2` (2-discount item pay), `head2.v` (item + fight + win), `fight22.v` (fight + win), `win_value` (shadow). | **None sees ground truth**—all estimate returns from partial, noisy player senses, inflating policy-gradient variance in a hidden-information game. |
| **Dead / vestigial parts** | Outputs `8` (`zoom`, masked `-1e4`), `11` (`legs` switch, forced `0`), `12` (`way`, unread); `map_sense` (`116,432` dead weights); `rdr_emb`; dead `aux` heads (`appear`, `fight`, `items`). | Violates Rule 7 ("nothing switched off is kept"). |

---

### 1.2 The Current 3.1 Student Specification (Decided vs. Proposed vs. Open)

Synthesizing `docs/BRIEF_3.1.md`, `docs/design/MELD.md` (§7 and 12-07 updates), `docs/design/MELD_FROM_3.0D.md`, `docs/design/STRATEGY_PLAN.md`, and `WORKLOG.csv` (`W-003`–`W-078`), the student model as currently specified has **four roles**, `LayerNorm` throughout, inputs read strictly by declared `(group, name)`, and **one joint policy optimizer** for `Head + Hands`:

```
  Sensed Inputs + Perceived Event List (never ground truth)
        │
        ▼
  ┌──────────────────────────────────────────────────────────┐
  │ 1. BRAIN (512 memory, 5 Hz / every 8 frames)             │
  │    Trained ONLY on simulator ground truth (detached).    │
  │    Pre-trained on teacher-played games before update 0.  │
  └─────────────────────────┬────────────────────────────────┘
                            │ explicit state beliefs (stop-gradient)
               ┌────────────┴────────────┐
               ▼                         │
  ┌─────────────────────────────────┐    │
  │ 2. HEAD (1024 memory, 5 Hz)     │    │
  │    Reads candidate rows as data │    │  rotated every 25 ms frame
  │    (all item pads, enemy, none).│    │  into current ego facing
  │    NO drawn target / NO dice:   │    │
  │    outputs row attention shares │    │
  │    + continuous learned signal. │    │
  └────────────┬────────────────────┘    │
               │ shares + weighted row   │
               │ facts/routes + signal   │
               ▼                         ▼
  ┌──────────────────────────────────────────────────────────┐
  │ 3. HANDS (512 memory, 40 Hz / every 25 ms frame)         │
  │    No bolted movement branch. Causal intra-frame draw:   │
  │    Body (joint keys) ─► Aim (61, 35) ─► Fire (2),        │
  │    plus Weapon key (10) & Mouse lift (2).                │
  └──────────────────────────────────────────────────────────┘

  ┌──────────────────────────────────────────────────────────┐
  │ 4. CRITIC (Separate network, training-only)              │
  │    Reads symmetric simulator ground truth (both players' │
  │    real positions, stacks, weapons, exact item timers).  │
  └──────────────────────────────────────────────────────────┘
```

#### Summary of Current Status by Component

| Area | Decided (`WORKLOG.csv` / Owner Word) | Proposed or Open in Current Docs |
|---|---|---|
| **Brain (`512`, 5 Hz)** | Size `512`; trained **only** on simulator truth (never pay, never human demos, never pulled to teacher's brain); reads rows (perceived event list); pre-trained on truth from teacher games before update 0 (`W-036`). | Exact row encoder for the event list; exact list of truth readout heads kept vs. unified from `track` / `trackz` / `ahead` / `control` / `tracker`. |
| **Head (`1024`, 5 Hz)** | Size `1024`, ticks 5 times/s; **weighs candidate rows by attention shares with no dice / no target draw** (`W-022`); candidate rows in 3.1 are **every physical item pad on the map** (major + minor), **the enemy** (real `ways_between` route to believed position), and **`no destination`** (`W-015`, `W-036`); pro holding places & style input dropped (`W-015`); sends `Hands` both the shares, the share-weighted mix of row facts/routes, and a continuous learned signal (`W-036`). | Exact internal architecture of `Head`; dimension and injection point of the learned signal to `Hands`; exact feature columns on each candidate row; build test proving a second weighing (`Where`) and dummy row kind enter with identical play. |
| **Hands (`512`, 40 Hz)** | Size `512`, 40 Hz; **no separate movement network** (`W-007`, `W-056`); principled intrinsic `Body -> Aim -> Fire` cross-references replacing 3.0d's `MoveAim` patch (`W-058`); keeps 3.0d's 7 angular-slide/closing/landing inputs and live `"coming or going"` hearing trend (`W-042`, `W-046`); aim sampled via `aim_dice` (`127 ms` lean memory); zero weapon locks/masks, gauntlet ammo reads full (`W-042`). | Exact joint body output (`54`-way `fwd x strafe x vert x walk` vs. `27` + `2`); layer widths/forms for `Aim` and `Fire` conditioning; dropping the non-binding `64/s` key-stamina budget & input (`MELD.md` §8.1). |
| **Critic (Training-only)** | Separate network reading full simulator truth from update 0 (`W-011`); 3.1 keeps 3.0c/3.0d's exact pay (`win_judge` included as temporary crutch), while Critic's real-outcome `win` head trains in shadow at `0` pay (`W-015`, `W-024`). | Critic hidden architecture/size; exact multi-head value split matching `items`, `fight`, `win_judge`, and shadow `win_result`; faster fade schedule on teacher value pull (`MELD.md` §3.7). |
| **Meld Mechanics** | Teacher is **3.0d's end** (`W-046`, `W-078`); student plays all its own frames; shadowing teacher is forced onto student's top-weighted row each 5 Hz tick (`W-036`); KL pull on all matched outputs fades to `0` on clock; `Head` shares rescaled over teacher-choosable rows before KL so minor pads are free from update 0 (`W-036`); opponents are self, earlier 3.1 saves, and frozen teacher (`W-015`), plus a non-training evaluation check vs. a mid-run save (`W-036`). | Length of the pull fade (`W-015`: decided when code is built); whether movement keys on the `"enemy"` row are pulled now that 3.0d paths to the enemy (`MELD.md` §8.4 vs. §7.3); exact conditional teacher evaluation under joint `Body -> Aim -> Fire` (`MELD.md` §8.3). |

---

### 1.3 Five Concrete Flaws & Gaps Found in the Current 3.1 Draft

Before finalizing the four part pages, five specific issues uncovered from `teacher/`, `game/`, `SPEC.md`, and 3.0d's end check need attention:

1. **Do NOT pull movement keys on the `"enemy"` row while the enemy is in view (`MELD.md` §8.4 trap).**
   - `MELD.md` §7.3 originally exempted movement keys on the `"enemy"` row because `3.0c` walked to the nearest item. `MELD.md` §8.4 and `FIGHT_PLAN.md` §5 propose pulling movement keys on `"the enemy"` everywhere now that `3.0d` paths to the believed enemy.
   - **Code & data check (`check.log:98`):** In `3.0d`, the legacy `legs` movement branch remained active at full strength, adding an RMS logit push of **`39.50` in contact**! Whenever `"the enemy"` is `3.0d`'s target, `legs` drives him straight along shortest-path navigation waypoints into the opponent's face, even mid-firefight.
   - **Ruling needed:** Pull movement keys on `"the enemy"` row **only when the enemy is out of view** (teaching blind chase navigation along `ways_between`), and **turn off movement-key pull when the enemy is noticed in view** (still pulling `Aim`, `Fire`, and `Weapon`), so the student's `Hands` learn real combat dodging and range control from pay rather than inheriting `legs`'s waypoint-charging habit.
2. **Sensory weapon-gating blinds the bot to Rockets and Grenades whenever he holds Lightning Gun (`game/game_inputs_belief.py:16`, `game/inputs_groups.py:193, 264`).**
   - Verified in code: `_in_rocket_aim` (`20` inputs) and `_splash_places` (`4` lip-splash inputs) check `self.weapon == RL` (`line 16`); `_in_lead` (`6` projectile intercept inputs) checks `LEAD_SPEED[self.weapon] > 0` (`line 193`); `_in_grenade_arc` (`6` inputs) checks `self.weapon == GL` (`line 264`).
   - Because `3.0d` holds `LG` `78%–82%` of the time, **all `36` projectile/splash/arc inputs read `0.0` almost the entire match**. He cannot see that a floor-splash, wall-backstop, corner-lip rocket, or doorway grenade arc is available until *after* blindly switching off LG and eating a `425 ms` firing lockout.
   - **Fix for the student's input groups:** Compute rocket-aim, lip-splash, and rocket-lead geometry whenever `self.has[:, RL]` and `ammo[RL] > 0` (regardless of weapon currently in hand), and grenade-arc geometry whenever `self.has[:, GL]` and `ammo[GL] > 0`. (`teacher/` keeps reading `0` when not in hand via a simple mask inside `teacher/` so teacher parity is untouched.)
3. **`z_head` (the Head's learned signal to Hands) will starve during distillation unless wired directly to the action heads.**
   - During updates `0 -> fade_end`, `Hands` receive strong KL supervision matching the teacher's `Body`, `Aim`, `Fire`, and `Weapon` probabilities conditioned on `top_row`. Because the teacher has no `z_head`, `Hands` can minimize distillation loss completely using `40 Hz` local observations + `top_row`, leaving `z_head`'s incoming weights near zero (repeating `head2.plan_in`'s historical fate).
   - **Fix:** Inject `z_head` not only into the `Hands` GRU input, but also directly into the post-GRU action readout trunk (via a zero-initialized residual adapter), so `z_head` gets an immediate, 1-hop PPO policy-gradient path from combat and game outcomes from update 0.
4. **Double-radians bug in `game_inputs._in_where_the_brain_expects_the_enemy` (`SPEC.md:2587`).**
   - Confirmed by `tests/names/findings.py`: the simulator's 6 `forward/left` future-enemy columns pass `F.yaw` (already in radians) through `np.radians()` a second time (`23°` of yaw rotates the vector by `0.4°`, leaving it in near-world `x, y` instead of player facing).
   - **Fix:** Do not feed these legacy simulator columns to the student. Have the student `Hands` and `Head` read the student `Brain`'s own future-position forecasts directly, rotated cleanly once per frame by `btoken._unturn` (`teacher/btoken.py:98`).
5. **Two lingering legacy behaviors to clean up in the student:**
   - **Frame-0 post-spawn blind gap:** In `teacher/head2_torch.py:184`, `valid` stays `0` after a reset until the next 8-frame tick (`up to 175 ms` of zero head output). In the student, tick `Brain` and `Head` immediately on frame `0` of any round/match start (and on respawn) so `Hands` never act without a live `Head` state.
   - **Absent-pad masking & non-binding key budget:** Unlike the teacher (which could pick an absent `RG` on Lost World or `YA2` on Aerowalk and get stuck, `data/reads/teacher_decision_path.md` §1), variable-length pad rows only exist for pads physically on the map. Drop the `64/s` key-stamina budget and input for the student (`MELD.md` §8.1: 5 fingers at `100 ms` hold cap at `50/s`, so `64/s` never binds).

---

## Part II: Research & Quantitative Diagnosis — Why "Strategy = Picking a Place" Cannot Produce Real Duel Play

### 2.1 The Hard Evidence from 3.0d's 200-Game End Check

Comparing `3.0c` vs. `3.0d` (`docs/runs/3.0d/end_compare/own_hands/check.json`, 200 ten-minute games across 10 maps, each under its own saved settings) alongside measured pro benchmarks (`docs/research/MECHANICS.md`, `DUEL_STRATEGY.md`, `FIGHT_PLAN.md`) makes the strategic gap unmistakable:

| Metric (200 games, 10 maps) | `3.0c` End (Control) | `3.0d` End (Teacher for 3.1) | Pro Duel Reality / Tactical Need |
|---|---:|---:|---|
| **Match Win Rate / Frag Share** | `14.5%` (`29–171`) / `30.8%` | **`85.5%` (`171–29`) / `69.2%`** | Strong baseline teacher |
| **Target = `"the enemy"` (All / Ahead)** | `4.0%` / `5.8%` | **`11.8%` / `18.4%`** | Improved `3x`, yet still `81.6%` item-pad routing when ahead |
| **Fights Begun Ahead : Behind** | `0.74` (`4,638 : 6,285`) | **`1.35` (`6,272 : 4,639`)** | Right direction: initiates more when stacked |
| **Frag within 10 s of Enemy-Target Contact** | `38.7%` (`104 / 269`) | **`59.9%` (`582 / 972`)** | Closes kills once an advantageous hunt starts |
| **Time Owning RL / RG / LG** | `58.7%` / `9.5%` / `64.0%` | **`66.1%` / `14.5%` / `82.3%`** | Owns RG `45.4%` Aerowalk, `30.7%` Hektik, `28.0%` Bloodrun |
| **Weapon Held in View (RL / RG / LG)** | `20.2%` / `0.9%` / `64.3%` | **`10.2%` / `0.25%` / `82.1%`** | **Holds LG ~99% of the time he owns it** |
| **Weapon Held Out of View (RL / RG / LG)** | `18.1%` / `0.9%` / `60.1%` | **`11.7%` / `0.25%` / `78.2%`** | **Never pre-holds RG for angles or RL for corners** (plus leaks `500 u` LG hum!) |
| **Shots per Minute (RL / RG / LG / GL)** | `2.55` / `0.07` / `108.9` / `0.00` | **`1.38` / `0.02` / `153.6` / `0.00`** | **RL shots dropped 46%; RG is 1 shot per 50 min; zero GL spam** |
| **Share of Frags (LG / RL / RG / Other)** | `78.8%` / `14.9%` / `0.4%` / `5.9%` | **`93.53%` / `4.02%` / `0.08%` / `2.37%`** | Balanced trio in human play (burst RL/RG opens or finishes; LG tracks midrange) |
| **Unseen / Spam Damage per Minute** | `11.6` | **`17.5`** | Minimal deliberate pre-rocket / item-pad timing denial |
| **Silent Walk / Crouch Share** | `0.01%` / `0.00%` | **`0.02%` / `0.00%`** | Pros routinely walk/pause near contact to mask `0.34 s` footsteps & listen |

### 2.2 Why This Happens: The Physics & Game-Theory Root Causes

In Quake Live duel (`docs/research/MECHANICS.md`), weapons are **geometry-specialists**, not interchangeable DPS sticks:

- **Lightning Gun (`120 DPS` continuous hitscan, `1.75x` knockback, capped strictly at `768 units`):** Instant hitscan with zero reload lock. In an **open room inside `768 units`**, LG at `44.5%` accuracy deals **`53.4` guaranteed DPS** while pinning the opponent's movement.
- **Railgun (`80` burst hitscan, `8,192 units` range, `1,500 ms` reload / `1,900 ms` earliest swap):** Open-floor DPS is only `53.3` (`24.3` at `45.6%` accuracy), and missing or firing in the open inside `768 u` leaves you helpless for `1.9 s` (`~100` LG damage taken!). Railgun is dominant in **two geometric regimes**:
  1. **Beyond `768 units` (`0` LG damage vs. `80` instant Rail damage).**
  2. **Corner-peeking & entry/exit chip (`0.2 s` exposure -> `80` damage -> `1.5 s` behind cover = `80:10` trade)**—either to soften a stacked enemy *before* committing, or to punish a chaser while retreating ("playing backwards", `PRO_INTERVIEWS.md`).
- **Rocket Launcher (`100` direct / `84` splash in `120 u` radius, `800 ms` refire, `1,000 u/s` projectile speed):** At `400 u` (`0.4 s` flight), a `320 u/s` runner moves `128 u` (`> 120 u` splash radius), so open-field midrange rockets miss. Rocket Launcher dominates at **chokepoints/doorways, high-ground lips looking down at floors, jump-pad/drop landings (zero air control in QL), point-blank `< 250 u` brawls, and timed blind pre-rockets `1–2 s` before an enemy arrives at an item pad or corner**.
- **Weapon-Swap Lockout (`425 ms` = `17` frames of zero firing) & Weapon Hum (`500 u` radius on RG and LG):** You cannot wait until an enemy walks into midrange view to decide your weapon—switching mid-fight forfeits `~23` expected LG damage upfront. Pros **pre-stage both their spatial angle and their weapon in hand *before* line-of-sight opens**, and hold silent RL when hiding within `500 u` so LG/RG hum does not give away an ambush.

Now look at what happens when the strategy head can only output **one destination point** (`item pad` or `enemy believed position`):
1. Every destination feeds `Hands` the **shortest navigation path directly onto that point**.
2. Running the shortest path to an item pad or to the enemy drags the bot through open connectors straight into `< 600 u` continuous line-of-sight.
3. Inside `< 600 u` continuous line-of-sight—with `36` projectile inputs zeroed while LG is held, and against a self-play clone doing the exact same rush—**keeping LG glued in hand 82% of the time is locally optimal!** No amount of reward tweaking (`RAIL_FAR_PAY`) can teach rail-peeking or doorway rocket traps to a network whose only strategic vocabulary is *"run shortest path to point X."*

### 2.3 Research Synthesis: How Competitive RL Agents Solve Tactical Hierarchy & Adaptation

Surveying competitive multi-agent RL (`AlphaStar`, `Quake III FTW`, `OpenAI Five`, `Tencent Solo/HMS`, and modern In-Context / Meta-RL opponent modeling; `docs/research/BOTS.md`) alongside our project constraints (`Rule 13`: no human-demo imitation; `Rule 14`: no scripted options/locks; `<user_rules>` Rule 4: simplicity wins) yields five clear architectural principles:

1. **Relational Entity Self-Attention + Pointer Selection (`AlphaStar`, `HMS`):**
   - Strategic state in spatial games is a **set of typed entities** (items, map zones, opponent belief, self), not a fixed column list. Running 2 lightweight Transformer self-attention layers over entity rows lets every candidate absorb context from *all other* candidates (e.g., Red Armor's embedding sees Mega Health's timer `10 s` offset and the Enemy's distance to both) before the recurrent core decides. Pointer attention scores rows directly as data, so new row types require zero output-layer surgery.
2. **Factorized Goal = Objective (`What`) + Spatial Stance (`Where`) + Continuous Latent (`FTW`, `AlphaStar`, `BRIEF_3.1.md`):**
   - Separating *what game object matters* (`What`: Red Armor, Mega, Enemy) from *where to play it from* (`Where`: directly on it vs. an overlooking high-ground zone, rail sightline zone, or cutoff choke zone) plus a *continuous latent vector* (`z_head`) gives the fast controller complete tactical geometry without brittle hand-named discrete verbs (`push`, `hold`, `retreat`, `trap`).
   - Why continuous `z_head` beats named discrete verbs: real Quake plays sit on a continuous spectrum (e.g., *kiting backward toward Yellow Armor while pre-rocketing a doorway behind you* is simultaneously item-cycling, retreating, and area-denial). Let PPO shape `z_head` end-to-end.
3. **Autoregressive Intra-Frame Conditioning (`AlphaStar` Action Embeddings, `Tencent Solo`):**
   - Whenever simultaneous outputs have hard physical interaction within one frame—here `425 ms` weapon-swap blackouts, `100 ms` finger locks, self-strafe crosshair slide, and `1,500 ms` rail-fire lockouts—sampling them independently creates mismatched joint actions (e.g., switching to Rail while stepping *out* of cover, or firing Rail on the frame a big flick overshoots). Autoregressive embeddings (`Body -> Weapon -> Aim -> Fire`) solve joint coordination cleanly with linear output size (`54 + 10 + 61 + 35 + 2 = 162` logits instead of `54 x 10 x 61 x 35 x 2`).
4. **In-Context Opponent Adaptation via Event-History Cross-Attention + Truth Auxiliary Predictions (`ToMnet`, In-Context RL):**
   - Humans (`rapha`, `toxjq`, `k1llsen`; `PRO_INTERVIEWS.md`) adapt within `2–5` minutes by remembering *discrete interaction episodes* ("last two times Red came up, he entered via upper teleporter"; "when chipped for 80, he still pushed").
   - A raw 5 Hz GRU struggles to preserve exact episodic contingencies over `3,000` ticks (`10` minutes), whereas **cross-attending over a compact ring buffer of the last `64` perceived discrete events** makes multi-minute pattern recognition effortless. Training a dedicated persistent slice of the `Brain` (`128` of its `512` dims) to predict *this opponent's next tactical reaction* against simulator truth builds a calibrated latent opponent profile with zero hand-crafted style labels.
5. **Asymmetric Ground-Truth Critic + Diverse Punishers (`AlphaStar` League, `JueWu` Multi-Head Value):**
   - `AlphaStar`'s single largest ablation gain (`22% -> 82%` win rate) came from giving the training-only Critic full symmetric ground truth; its single largest strategic-robustness gain (`6% -> 62%`) came from **league diversity + main exploiters** that specifically punish single-strategy blind spots (like noisy W-key LG rushing).

### 2.4 Anti-Patterns We Must Explicitly Reject

To keep the model clean (`<user_rules>` Rule 4), we should **not** do any of the following:
- **No named discrete tactical modes** (`contest / hold / push / retreat / spam`). If a designer has to define the boundary between "hold" and "delay", the network spends capacity fighting the boundary. `What + Where + z_head` covers all of them smoothly.
- **No separate sub-networks or split optimizers for fighting, weapons, or horizon pulls** (no `fightnet`, no `slowplan`, no `weapon_head` trained apart). One `Head` + one `Hands`, one PPO loss, one policy optimizer.
- **No permanent shaping bounties for specific weapons, blind spam, or standing on high ground.** As `RAIL_FAR_PAY = 0.20` (`0.02` shots/min) proved, weapon bounties either get ignored when geometry is missing or induce theatrical spam that loses matches. Fix the geometry, inputs, causal coupling, and opponent pool—then let win/combat pay decide when a rail or pre-rocket actually raises win probability.

---

## Part III: Proposed Long-Term Architecture & 3.1 Accommodation Blueprint

Following `CLAUDE.md` Rule 1, each architectural choice is stated first as **the right design if built from nothing**, followed by **its build cost here and how 3.1 accommodates it without a future meld**.

---

### 3.1 Shared Representation: Typed Entity Table + 64-Event Perceived Match Ring

#### 1. The Right Design from Scratch
Replace flat positional input arrays with two structured tables built once per frame/tick from player senses and map geometry (never ground truth):

**A. Typed Candidate / Entity Table (`R` rows, variable per map, projected per type to `D = 128` with `LayerNorm`):**

| Row Kind | Count | What It Holds (All from Player Senses + Map Graph + Detached Brain Beliefs) |
|---|---:|---|
| **`self`** | `1` | Health, armor, effective stack `min(H+A, 3H)`, velocity, on-ground/landing time, crouch/walk/finger timers, weapons owned & ammo (gauntlet = full), weapon in hand & cooldown, score diff, time left (`sin/cos` clock phases + match fraction). |
| **`item_pad`** | `N_pads` (`~18–32`) | One row per physical pad on the map (MH, RA, YAs, GA, all weapons, 50/25 HP, shard/bubble groups). Holds: item type embedding, marginal stack/weapon gain to *me* now & estimated marginal gain to *enemy* (from Brain stack belief), perceived pad state (`seen_up`, `seen_gone`, believed seconds to respawn + uncertainty), **my route** (`t_me`, `step_fwd`, `step_left`, `dz_me`, jump-link flag), **enemy's believed route** (`t_en`, race margin `t_en - t_me`, arrival vs. spawn `t_me - t_spawn` & `t_en - t_spawn`), sightline from me now (`dist`, `clear_los`, `crosses_enemy_lof`), and Brain `1 / 2 / 4 s` enemy-arrival probability at this pad. |
| **`enemy`** | `1` | Seen/believed relative 3D position + spreads, velocity & hearing closing trend, time since seen/heard, **Brain HP & Armor quantiles (`q10, q50, q90` separately)**, weapon-in-hand (9) & weapons-owned (6) probabilities, enemy reload timer (`enemy shots: reloading`), **route to believed position** (`t_me`, `step_fwd`, `step_left`, `dz_me`), **combat range regime** (`dist`, `in_splash_range < 300 u`, `in_lg_range <= 768 u`, `rail_only_range > 768 u`), and **Brain 5-second fight-outcome forecast** (`P(kill_5s)`, `P(die_5s)`, expected net damage). |
| **`zone`** | `K_zones` (`<= 24`) | One row per map zone (`game/zonemap.py`), carrying **objective map & moment facts only** (zero pro frequencies, zero hand-written worth): my route (`t_me`, `step_fwd`, `step_left`, `dz_me`), enemy believed route (`t_en`), Brain probability enemy is in this zone now or passes it in `1 / 2 / 4 s`, elevation advantage & clear-sightline flags (by weapon range band: `< 350 u`, `350–768 u`, `> 768 u`) from this zone to Mega, Red, and Enemy's believed zone, local cover fraction, and exit count. |
| **`no_dest`** | `1` | Null route (`0` step, `0` travel time) allowing pure local footwork / holding ground without navigation pull. |

**B. Perceived Match Event Ring (`L = 64` most recent discrete events, `D_ev = 64`):**
A lightweight per-seat circular buffer updated by `game/` whenever the player **perceives** a discrete game event (never on unseen truth):
- **Event types (6):** `own_pickup`, `enemy_pickup_perceived` (seen or heard), `contact_exchange` (logged when a sighting ends or every `2 s` in sight: zone, weapon seen, damage dealt/taken, whether enemy closed or retreated), `sound_cue` (footstep/jump/drop/hum/fire heard out of view + closing trend), `frag_or_death` (weapon, zone), `pad_checked` (pad seen up or empty).
- **Columns per event:** `[type_one_hot, pad_or_zone_id, weapon_id, dmg_dealt, dmg_taken, enemy_closed_flag, log_time_ago, exact_sec_ago_mod_35, exact_sec_ago_mod_25, score_diff_then]`. *(Including `sec_ago / 35` and `sec_ago / 25` gives the network exact item-respawn phase arithmetic directly from the pickup event!)*

#### 2. Cost Here & How 3.1 Accommodates It
- **Already built in `game/`:** `ways_between.py` (all-pairs travel times & next steps on full `RouteField`), `zonemap.py` (`<= 24` zones per map), `order_maps/<map>.npz` (bitpacked visibility `vis`), and per-item tracking in `game_senses.py`.
- **What to build in 3.1:** Build the Entity Table (including `zone` row features, precomputed per map at load for static zone-to-pad sightlines/elevation) and the `64`-row Event Ring in `game/` now. Even while `zone` rows are masked out of `Head`'s `Where` pointer during 3.1's distillation, `Brain` and `Head`'s self-attention can read them from Day 1 (or mask them cleanly via Build Test #3). Zero future input-shape changes required.

---

### 3.2 Brain (`512` Memory, 5 Hz, Truth-Only): Kinematics + Tactical Forecasts + In-Context Opponent Profile

#### 1. The Right Design from Scratch
Keep the strict rule (`CLAUDE.md` Rule 11): **the Brain learns exclusively from simulator ground truth (`detach()` before `Head` and `Hands`), pre-trained on teacher games before update 0.** Structure its `512` recurrent state cleanly for both immediate tracking and long-term opponent learning:

1. **Inputs (5 Hz tick):**
   - 8-frame `mean + max` of frame-level sensory groups (preserving single-frame sound/glimpse spikes, as `belief.py` proved), **excluding** any self-intent/target columns.
   - Cross-attention (`4` heads, `D = 128`) from the previous Brain state over the **Entity Table** and the **64-Event Perceived Match Ring**.
2. **Split Recurrent State (`512 = 384 Tactical + 128 Opponent Profile` `LayerNorm` GRU):**
   - **`s_tactical` (`384` dims):** Tracks current match state (enemy position, stack, timers); resets at match/round end (never on death).
   - **`s_opponent` (`128` dims):** Slower update-gate bias (`chrono` `25` to `3,000` ticks = `5 s` to `10 min`), reading the `64`-event ring. Resets at match end in 3.1/3.2, and can optionally persist across multi-game series against the same opponent in 3.3+ without changing a single weight!
3. **Three Truth-Supervised Output Heads (All Graded Before Update for Honest Prequential Readouts):**
   - **H1 — Current Hidden State (from `s_tactical`):**
     - Enemy 3D map-convertible position + `xy/z` log-spreads; `24`-zone categorical; speed & direction.
     - **Separate Health (`q10, q50, q90`) and Armor (`q10, q50, q90`) quantiles** (pinball loss—replaces coarse 4-band stack alone, because `175H/100A` vs. `100H/175A` dictates LG all-in vs. rail-chip!).
     - Weapon in hand (`9`-way) and weapons owned (`6` binary).
   - **H2 — Spatial & Combat Outcome Forecasts (from `s_tactical` + Entity rows, placed directly onto Entity rows for `Head`):**
     - **Per-Pad & Per-Zone Pass/Arrival Chance (`1, 2, 4 s`):** Shared row-scorer `MLP(concat(s_tactical, row_geom)) -> 3 logits` against rollout future truth (`tracker.py` `pass_logits` generalized cleanly to all entity rows).
     - **5-Second Fight Forecast (on the `enemy` row):** Trained on frames where contact occurs within `2 s` (`FIGHT_TRUTH`): `[P(enemy_dies_5s), P(self_dies_5s), E[dmg_dealt_5s], E[dmg_taken_5s]]`. Gives `Head` a learned, truth-calibrated measure of whether a fight right now is uneven in our favor (Rule 16).
     - **Control Forecast (`next_1`, `next_2` MH/RA share):** Trained via 90-second hindsight ring (`control.py`).
   - **H3 — Opponent Habit Forecasts (from `s_opponent` + situation context, `BACKLOG B-1`):**
     - Graded against what *this opponent* actually does in the rollout:
       1. *Post-chip reaction:* Given damage taken `>= 50` out of close lock, `P(opponent closes distance within 3 s vs. retreats)`.
       2. *Engagement weapon habit:* Given contact in `< 350 u / 350–768 u / > 768 u`, `P(opponent switches/fires RL, RG, LG)`.
       3. *Major-item approach habit:* When contesting upcoming MH or RA, categorical distribution over which neighboring zone the opponent enters from.

#### 2. Cost Here & How 3.1 Accommodates It
- Replaces 5 fragmented readout modules (`track`, `track_z`, `ahead`, `control`, `head2.trk`) with **one coherent `Brain` module** (`~1.2M` weights).
- **In 3.1:** Build `s_tactical (384) + s_opponent (128) = 512` and H1 + H2 from update 0 (all truth labels *already exist* in `game_truth.py`, `ahead.py`, `tracker.py`, and `control.py`!). H3's readout layer (`128 -> habits`) can either train in truth-only shadow from 3.1 update 0 (zero risk to policy distillation because `s_opponent` starts small/regularized) or attach in 3.3 onto `s_opponent` with zero architecture surgery. **Recommendation:** Train H1 + H2 in 3.1 pre-training & run, and include the `s_opponent` slice + Event Ring cross-attention in the 3.1 `Brain` trunk from Day 1 so no meld is ever needed for `B-1`.

---

### 3.3 Strategy Network (`Head`, `1024` Memory, 5 Hz): Entity Transformer + Dual Pointer (`What`, `Where`) + `z_head`

#### 1. The Right Design from Scratch
Make the `Head` a genuine **relational spatial reasoner**, not a flat item-slot scorer:

```
  Entity Rows [self, no_dest, pads..., enemy, zones...] (R x 128)
        │
        ├─► 2x Pre-LN Self-Attention Blocks (4 heads, D=128, FFN 256)
        │   (Every pad, zone, and enemy row sees all other timers, routes, and sightlines)
        │
        ├─► Cross-Attention from [self, enemy] to 64-Event Match Ring
        │
        ▼
  Pooled Context + self_tok + s_brain (512) + prev_head_state_echo (prev shares + top age)
        │
        ▼
  LayerNorm GRUCell (1024, 5 Hz + immediate tick on round-start / respawn, chrono 1..150 ticks)
        │
        ├──► 1. WHAT Pointer:  Query_what(h_head) · Key_what(rows) / sqrt(128)
        │       ──► softmax shares w_what over [no_dest, item_pads..., enemy]  (NO DICE)
        │       ──► c_what = sum_i w_what[i] * row_emb[i]
        │
        ├──► 2. WHERE Pointer: Query_where(h_head, c_what) · Key_where([at_What, zones...]) / sqrt(128)
        │       ──► softmax shares w_where over [direct_to_What, zones...]     (NO DICE)
        │       ──► route_packet = mixed route & geometry of chosen What + Where
        │
        └──► 3. TACTICAL INTENT z_head: Linear(1024 -> 64) + LayerNorm + tanh
                (Continuous 64-dim latent conditioning posture, weapon staging, stealth, spam, range)
```

**Why this exact three-part output (`w_what`, `w_where`, `z_head`) solves deep duel strategy without heuristics:**

| Duel Tactic | `w_what` (Objective) | `w_where` (Spatial Anchor) | `z_head` -> `Hands` Execution |
|---|---|---|---|
| **Direct pickup / fast rotation** | `0.85` Red Armor, `0.15` nearby shards | `0.95` `direct_to_What` | Fast strafe-jump along route (`> 400 u/s`) |
| **Stage & rail-peek before pushing** | `0.70` Red Armor, `0.30` Enemy | `0.85` High Overlook Zone (`> 768 u` sightline + cover) | Pre-select **RG**; peek corner, fire `80` entry rail, step behind cover during `1.5 s` reload; if hit lands, next tick shifts `w_what -> Enemy`, `w_where -> direct`! |
| **Doorway pre-rocket / pad denial** | `0.75` Mega Health (spawning in `3 s`), `0.25` Enemy | `0.80` Upper Lip Zone overlooking Mega | Pre-select **RL**; hold high ground; fire timed rockets onto pad/choke `1.5 s` before `t_en` arrives |
| **Ambush / silent trap** | `0.90` Enemy (heard approaching, `trend < 0`) | `0.85` Doorway / Corner Zone | Pre-select **RL** (no `500 u` LG/RG hum!) + **walk/stand** (`0` footstep noise); hit `100` point-blank rocket on entry, swap to LG to finish |
| **Out-of-control "play backwards" (kite & chip)** | `0.65` Yellow Armor, `0.35` Enemy (chasing) | `0.90` `direct_to_What` (retreat route) | Move along retreat vector toward YA while facing backward at choke firing defensive **RL / RG** chip, breaking LOS instead of taking 50/50 open LG |
| **Desync / delay an item** | `0.80` Red Armor (up now, MH taken `10 s` ago) | `0.80` Adjacent Guard Zone (not touching pad yet) | Guard pad with **RL/RG** for `4–5 s` without picking it up early, preventing `35 = 25 + 10` sync |

**How Hands receive the rows without the "opposite-routes cancel out" bug (`MELD.md` §3.5):**
Pass `Hands` a clean, fixed-width **Goal Packet** every frame (with directional vectors rotated into `Hands`' current 40 Hz yaw):
1. `z_head` (`64` dims).
2. Share-weighted feature/route mix `c_what` + `c_where`.
3. **Top-1 and Top-2 row routes & shares explicitly** (`top1_share, top1_route, top1_kind_emb`, `top2_share, top2_route, top2_kind_emb`, plus entropy/peakedness of `w_what`). That way, a `55 / 45` split between Mega and Enemy tells `Hands` *"primary route is Mega, secondary threat/aim focus is Enemy at bearing X"* rather than averaging two opposite unit vectors to `(0, 0)`!

#### 2. Cost Here & How 3.1 Accommodates It
- Parameter count for `Head` (`2` attention blocks at `D = 128` + `1024` `LayerNorm` GRU + dual pointer projections) is **`~4.3M` weights**, evaluated only **once every 8 frames (`5 Hz`)**—so amortized compute is equivalent to `~0.5M` weights at 40 Hz (well within the current 6-minute/update budget).
- **Exact 3.1 Meld Behavior:**
  - Build **both** `What` and `Where` pointers in 3.1.
  - During `3.1`, mask `zones` in `Where` (`-inf`, so `w_where[direct_to_What] == 1.0`). That satisfies Build Test #3 (`BRIEF_3.1.md:78`, `MELD.md` §5.3) natively and aligns `What` 1-to-1 with 3.0d's 9 targets (`none`, `MH`, `RA`, `RL`, `RG`, `LG`, `YA`, `YA2`, `EN`) plus free minor pads!
  - In `3.2`, flip one config mask (`enable_where_zones = true`) to open spatial tactical staging—**zero weight surgery, zero meld**.

---

### 3.4 Hands (`512` Memory, 40 Hz): Unified Sensorimotor Controller & Full Causal Action Chain

#### 1. The Right Design from Scratch
One clean `512`-unit `LayerNorm` GRU at 40 Hz with **nothing bolted beside it** (`no legs branch`, `no MoveAim patch`, `no 3 dead outputs`), executing the full intra-frame causal chain:

1. **40 Hz Encoder:**
   - Named sensory groups (own physics/fingers/mouse, dense local wall/floor/sight/cover rays, enemy sight/slide/closing/dodge, projectiles in flight, **always-on owned-weapon affordances** for RL floor/wall/lip/lead and GL arc, plus explicit perceived enemy range flags `dist / 1000`, `in_lg_range <= 768 u`, and `cover_step_dist`).
   - Lightweight entity cross-attention (`2` heads, `D = 96`) over visible projectiles, nearby small items (solving "pickups on the way without a route detour" naturally!), and Brain beliefs rotated into current 40 Hz facing.
   - `Head`'s Goal Packet (`z_head`, `c_what`, `c_where`, Top-1/Top-2 ego-rotated routes & shares).
2. **Fast Core & Direct Head Conditioning:**
   - `h_t = LayerNormGRUCell(enc_t, h_{t-1})`.
   - **Action Trunk:** `u_t = h_t + ZeroInitLinear(goal_packet_t)`—ensuring `z_head` directly conditions every motor, weapon, aim, and fire decision with a 1-hop gradient path.
3. **Full Causal Intra-Frame Action Heads (`162` total active logits, 5 distributions, zero dead outputs):**
   - **Step 1 — Joint Body (`54` choices = `3 fwd x 3 strafe x 3 jump/crouch x 2 walk`):**
     - Why `54` (`body x walk` together) is cleaner than `27 + 2`: as verified in `game/game_keys.py:103–109, 144`, `crouch` and `walk` share the **Little finger** and `walk_no_jump` couples `walk` with `jump`. Making `Body` one `54`-way categorical lets `keys_will_play` compute an **exact 54-bit equivalence mask** over locked fingers in one pass, enables seamless silent-walk + movement combinations, and keeps body entropy bonus at `0`.
   - **Step 2 — Weapon Key (`10` choices: keep + 9 weapons) & Mouse Lift (`2` choices), reading `(u_t, played_body_11)`:**
     - Conditioning `Weapon` on `played_body_11` (and `z_head` inside `u_t`) lets `Hands` trigger a `425 ms` weapon swap specifically on frames where `Body` is stepping behind cover or staging before a peek, and never mask any owned weapon (`W-042`).
   - **Step 3 — Aim (`61` turn, `35` pitch), reading `(u_t, played_body_11, weapon_action_10)`:**
     - Two-layer residual MLP (`hidden 128`, `LayerNorm` + `SiLU`/`Tanh`), compensating crosshair velocity for self-strafe/jump (`played_body_11`) and active/upcoming weapon (hitscan tracking vs. floor-rocket flick). Sampled through `aim_dice` (`127 ms` lean memory during 3.1).
   - **Step 4 — Fire (`2` choices), reading `(u_t, played_body_11, weapon_action_10, drawn_aim_4)`:**
     - Reads `turn/10, tanh(turn/5), pitch/10, tanh(pitch/5)` (`4` numbers) so high-consequence shots (`1,500 ms` Railgun or `800 ms` Rocket) hold fire on frames where a flick overshoots and pull the trigger on the exact frame the crosshair crosses the target or floor point.

#### 2. Cost Here & How 3.1 Accommodates It
- Smaller, faster, and cleaner than the teacher's `Hands + Attn + Legs + MoveAim` (`~1.8M` weights vs. `~2.0M` + numpy overhead, with `legs_prep()` eliminated for student seats).
- **Exact Meld Pull Alignment (`MELD.md` §8.3):**
  - Teacher's `27 x 2` factored `fwd * strafe * vert * walk` probabilities form the exact `54`-way target distribution, summed over the student's locked-finger equivalence sets (`KEY_SETS`) before KL divergence.
  - Teacher's `Aim` and `Fire` odds (`move_aim.learn_scores`) are evaluated conditioned on the **student's `played_body_11` and `drawn_aim_4`**—exact conditional behavioral cloning with zero distribution mismatch.
  - On the `"enemy"` row: pull `Body (54)` **only when enemy is out of sight**; pull `Aim`, `Fire`, and `Weapon` in sight (fading to `0` on the clock).

---

### 3.5 Symmetric Ground-Truth Critic (Training-Only)

#### 1. The Right Design from Scratch
A standalone training-only network (`~1.0M` weights, never exported to play saves or server) reading **symmetric two-player truth**:
- Both players' true 3D positions, velocities, facings, exact Health & Armor, weapons owned & exact ammo, weapon in hand & exact cooldowns, true distances/travel-times to every item pad, exact item respawn timers, frag scores, and match clock, **plus** detached summaries of the student's `s_brain`, `h_head` (and current shares), and `h_hands` (so the Critic knows what plan the partially-observed agent is currently committed to).
- **Multi-Head Value Decomposition (`JueWu` / `OpenAI Five` pattern):**
  - Separate linear/MLP heads on a `512`-wide `LayerNorm` residual trunk, one per reward stream at its natural discount:
    1. `V_items` (`gamma = 0.9998`, plus `0.999` during 3.1 if matching teacher's `v2` horizon).
    2. `V_fight` (`gamma = 0.999`: damage dealt/taken, frags, deaths).
    3. `V_judge` (`gamma = 0.9998`: 3.1's temporary `win_judge` delta pay; **deleted in 3.2**).
    4. **`V_win_result` (`gamma = 1.0`, undiscounted terminal `+1 / 0 / -1` match outcome, cut only at match end):** Trains on real match outcomes from **update 0 of 3.1** at `0` policy weight, logged against `win_judge` calibration at every check (`MELD.md` §4).

#### 2. Cost Here & How 3.1 Accommodates It
- Evaluated only on learner rollout frames during `ppo_prep` and `ppo_epoch` (zero cost in checks or live server).
- **Teacher value pull in 3.1 (`MELD.md` §3.7):** Because the teacher's blind value heads (`v`, `head2.v`) are strictly worse estimators than a truth-seeing Critic once the Critic warms up, **fade the teacher value pull `2x–3x` faster than the action pull** (e.g., value pull to `0` by update `25–30` while action pull fades over `~100` updates), or bootstrap advantages exclusively from the Truth Critic once its explained variance passes `0.5`.
- Because `V_win_result` is already calibrated by the end of 3.1, retiring `win_judge` in 3.2 (`BACKLOG B-4`) requires zero cold-start value instability.

---

## Part IV: How Strategy, Weapons & Opponent Learning Come Alive — Staged Roadmap (3.1 → 3.4)

A network can only learn behaviors that **its architecture can express**, **its inputs make observable**, **its reward values**, and **its opponents make necessary**. Here is how the four runs lock together **without ever needing another meld**:

| Stage | Network Changes | Game / Pay / Opponent Changes | What Behaviour Unlocks & How It Is Judged |
|---|---|---|---|
| **3.1 — The Meld** *(Immediate)* | Build full future-proof Student (`Brain 512` w/ `384+128` split, `Head 1024` w/ Entity Attn + `What` + masked `Where` + `z_head`, `Hands 512` w/ `Body[54]->Weapon->Aim->Fire`, `Truth Critic` w/ shadow `V_win_result`), Entity Table, `64`-Event Ring, and ungated owned-weapon RL/GL affordances. | Keep 3.0d's game & pay (`win_judge` kept). Distill from `3.0d` end (action pull `-> 0` over ~`80–100` updates; value pull `-> 0` by ~`25`; enemy-row movement pulled out-of-sight only). Opponents: self, 3.1 snapshots, frozen `3.0d` teacher. | **Prong 1 complete + Prong 2 wired.** Beats `3.0d` teacher (`> 55%` in 200-game check) and mid-run yardstick; non-flat `What` shares; picks up minor pads `3.0d` couldn't target; `V_win_result` calibrated; Build Test #3 passes (`Where` unmasked at zero init = identical play). |
| **3.2 — Real Duel Pay & Spatial Staging (`What + Where`)** | **Zero meld / zero surgery:** Unmask `Where` over `[direct_to_What, zones...]`; turn on Brain's `H2` fight-forecast & pass-forecast inputs onto Entity rows; drop `V_judge`. | **Retire `win_judge` (`B-4`), `RAIL_FAR_PAY`, and `STACK_BARE`.** Win pay = terminal game result via `V_win_result`; item pay = zero-sum stack-difference delta (`B-2`, optionally fading down as `V_win_result` carries stack worth). | **Tactical positioning & weapon diversity emerge:** High-ground item staging, `> 768 u` entry-rail peeks, doorway pre-rockets, item delay/desync, and out-of-control retreating (`What = YA` + defensive chip). Judge by win rate vs. `3.1` end, RG/RL damage & entry-hit share, survival rate when out-stacked (`< 0.35`, down from `0.42`). |
| **3.3 — League, Exploiters & Opponent Adaptation** | **Zero meld / zero surgery:** Activate Brain `H3` opponent-habit truth losses (`commit/retreat`, `weapon preference`, `approach zone`) on `s_opponent (128)`; test persisting `s_opponent` across multi-game series vs. same opponent. | **Expand opponent pool (`B-3`):** Frozen best of `3.0d`, `3.1`, `3.2` (each under its own saved `[player]` block, Rule 10) + **1–2 Main Exploiters** trained solely to beat the current main agent and periodically reset. | **Counter-play & mid-game adaptation (`B-1`):** Exploiters punish noisy footsteps (waking up `walk` stealth), predictable item rotations (waking up traps & fake cues), and W-key LG rushing (forcing cover-rail & doorway rockets). Measure win-rate gain from Game 1 to Game 3 against unseen fixed styles/exploiters. |
| **3.4 — Clean Hand / Aim Retrain** | **Zero meld / zero surgery:** Same `3.3` network. | Revisit hand mechanics / discrete turn-hold or filter overdrive (`W-043`, `W-076`) and remove `127 ms` correlated dice if superseded. | Eliminates the `±30°/frame` bang-bang LG shake (`40% -> < 10%`) while preserving `3.3`'s duel win rate and human play-test feel. |

---

## Summary Table of Concrete Recommendations on Open 3.1 Decisions

For cross-referencing with the other model's plan, here are my explicit calls on every open fork for `3.1`:

| Open Fork / Design Question | Recommendation | Quantitative Rationale |
|---|---|---|
| **1. Candidate representation & `Where` in 3.1** | **Typed Entity Table (`D = 128`) + 2-layer Entity Self-Attention + build both `What` and `Where` pointers now** (masking `zones` in `Where` during 3.1). | Costs `< 0.15 ms`/tick at 5 Hz over `~45` rows; lets `Head` see item-timer sync, race leads (`t_en - t_me`), and sightlines relationally; guarantees `Where` zones open in 3.2 with zero surgery. |
| **2. Perceived Event List design** | **`64`-event circular buffer of discrete perceived events** (`pickup`, `contact_exchange`, `sound_cue`, `frag/death`, `pad_check`) read via cross-attention by `Brain` and `Head`. | `64` discrete events span `3–6` minutes of duel interactions cleanly in `4 KB`/seat, enabling exact `25 s / 35 s` timer tracking now and in-context opponent habit learning in 3.3. |
| **3. Brain `512` internal layout** | **Split `512 = 384 Tactical + 128 Opponent Profile`**; unify `track`/`trackz`/`ahead`/`control`/`tracker` into one truth-only module with separate **HP & Armor quantiles (`q10, q50, q90`)** + per-row pass chances + 5 s fight forecast. | Preserves `512` decided size while reserving a clean persistent slow slot (`128`) for `B-1` opponent modeling without another meld. |
| **4. `Hands` causal chain & `walk`** | **Single `54`-way joint `Body` (`3x3x3x2` incl. `walk`) -> `Weapon (10)` + `Lift (2)` -> `Aim (61, 35)` -> `Fire (2)`.** | `crouch` and `walk` share the Little finger (`game_keys.py:103`); `54`-way body makes `KEY_SETS` finger-lock masks exact; putting `Weapon` after `played_body` aligns `425 ms` swaps with cover steps. |
| **5. `z_head` connection to `Hands`** | **`64`-dim `LayerNorm + tanh` vector fed into BOTH `Hands` GRU input AND post-GRU action trunk** (alongside Top-1 & Top-2 row routes/shares). | Prevents `z_head` from dying during 100 updates of teacher KL pull and gives `Head` direct leverage over weapon pre-staging, stealth walking, and range posture. |
| **6. Rocket / Grenade / Range inputs** | **Ungate `_in_rocket_aim`, `_splash_places`, `_in_lead`, and `_in_grenade_arc` from `weapon == RL/GL` to `owns RL/GL with ammo`**, and add explicit `in_lg_range (<= 768 u)` on `enemy`. | Eliminates the sensory Catch-22 where `36` projectile/splash inputs read `0.0` while holding LG (`82%` of frames). Teacher keeps old masking inside `teacher/` only. |
| **7. Enemy-row movement pull (`MELD.md` §8.4)** | **Pull `Body` movement on `"the enemy"` row ONLY when enemy is out of sight; NO movement pull when enemy is in view** (still pull `Aim`, `Fire`, `Weapon`). | `3.0d`'s `legs` branch still pushes `39.5` RMS in contact (`check.log:98`). Skipping in-sight movement pull prevents copying waypoint-rushing into open LG trades while still teaching blind chase routing. |
| **8. Fade schedule & value pull** | **Action KL pull fades linearly `1.0 -> 0.0` over updates `0 -> 80` (or `100`), followed by `>= 40` pure-pay updates; teacher value pull fades `0 -> 25`.** | Truth Critic sees full two-player state and rapidly outclasses teacher's blind value heads; `>= 40` pure-pay updates post-fade let `Hands` shed `legs` habits and use minor pads + `z_head`. |
| **9. Key budget (`64/s`) & frame-0 tick** | **Drop the `64/s` key budget & stamina input for student; tick `Brain` and `Head` immediately on match start and respawn.** | `64/s` cannot bind (`<= 50/s` max, `MELD.md` §3.11); immediate tick eliminates the teacher's `1–7` frame post-reset zero-output blind spot. |
