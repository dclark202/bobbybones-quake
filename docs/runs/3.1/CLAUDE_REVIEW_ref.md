# Cross-Review of `CLAUDE_REVIEW.md` (Gemini)

**Reviewed:** 2026-12-09 against [CLAUDE_REVIEW.md](file:///c:/Users/dacla/Documents/gh/qlbot2/docs/runs/3.1/CLAUDE_REVIEW.md), [GEMINI_REVIEW.md](file:///c:/Users/dacla/Documents/gh/qlbot2/docs/runs/3.1/GEMINI_REVIEW.md), `CLAUDE.md`, `WORKLOG.csv` (`W-015`–`W-079`), `SPEC.md`, 3.0d's 200-game check logs (`docs/runs/3.0d/end_compare/own_hands/check.{json,log}`), and the live code paths in `game/` and `teacher/`.

---

## Executive Summary

`CLAUDE_REVIEW.md` and `GEMINI_REVIEW.md` converge on roughly **80% of the core architecture**:
- Both diagnose the exact same Frankenstein failure in `3.0d` (`~90–93.5%` Lightning Gun frags, `~0%` Railgun frags, fragmented optimizers, dead `head2.gate = 0` plan channel, and opposing target scores).
- Both converge independently on **variable-length typed row tables**, **per-row Brain truth forecasts** (enemy arrival time and `5 s` fight outcome), a **`64`-event circular buffer of perceived match events** read by cross-attention to escape the `9.6 s` (`384`-frame) rollout learning window, a **`54`-way joint `Body` (`3x3x3x2` with `walk`) -> `Weapon` -> `Aim` -> `Fire`** chain in `Hands`, a standalone **ground-truth `Critic`**, and **Main Exploiters** post-meld.

Where `CLAUDE_REVIEW.md` **improves** on `GEMINI_REVIEW.md` (and should be adopted):
1. **Making `enemy` a variable-length row table (`1` row now, `K` forecast/emergence rows later)** rather than a single special row (§4.2).
2. **Opponent modeling without a separate habit sub-head (§5.4):** Simply letting the `Brain`'s standard truth forecasts cross-attend over the `64`-event match log—and testing whether forecast error drops from the first third to the last third of a match—is cleaner and simpler than bolting on dedicated opponent-style heads.
3. **Differential fade rates during the meld (§4.6):** Fading the pull on `Head` shares faster than on `Hands` motor outputs so `3.0d`'s `slowplan` collector bias (`-5.59` against the enemy) leaves early.

Where I **disagree** with `CLAUDE_REVIEW.md` (including three concrete bugs from code paths `CLAUDE_REVIEW.md` §1 notes it did not read):
1. **Reject §4.1 / Fork 1 (giving `Hands` free 40 Hz attention logits over strategic rows with `log(head_share)` as only a starting bias):** At `40 Hz`, unbounded `Hands` query-key logits easily overpower `log(head_share)`, letting `Hands` override `Head`'s choice, breaking share readability, and flattening `Head` into a passenger (a failure `CLAUDE_REVIEW.md` §5.9 itself predicts).
2. **Reject §3.2's blanket movement pull on `"the enemy"` row while in view:** `CLAUDE_REVIEW.md` checked `legs`'s small weight norms (`0.20, 0.46`) in `metrics.jsonl` but missed `d30.legs_add_contact = 39.50` in `check.json`—the legacy route-walker still slams a `39.5`-RMS logit push onto movement and turn *during firefights*. Pull enemy-row movement **out of sight only**.
3. **Disagree that missing Rocket/Rail play is purely "where fights happen" with no input/weapon bottleneck (§5.1):** Reading `game/game_inputs_belief.py:16` and `game/inputs_groups.py:193, 264` (unread in `CLAUDE_REVIEW.md`) shows **all `36` rocket-splash, corner-lip, projectile-lead, and grenade-arc inputs are hardcoded to `0.0` whenever LG is in hand (`82%` of frames)**. That sensory Catch-22—plus the `double-radians` bug in `SPEC.md:2587`—must be fixed in `3.1`.
4. **Reject §4.5 / Fork 3 (delaying `3.1` to change the hand/aim config first):** Directly contradicts owner decision `W-043` and breaks teacher-student hand parity (`3.0d` trained under `aim_1.0`; changing the hand before the meld invalidates the teacher's `61`/`35` aim logits and the `Rule 21` yardstick). Fade the `turn`/`pitch` KL pull earlier instead, then fix aim post-meld.
5. **Disagree with deferring `Where` (`zones`) to `3.4` and adding a 5 Hz "Weapon Table" in `Head` (§5.4, §5.6):** Launching `3.3` exploiters before the bot has `Where` (`zones`) forces it to fight rail/trap exploiters while still restricted to shortest-path point rushing; and a 5 Hz Weapon Table duplicates `Hands`'s 40 Hz `weapon_key` + `z_head`.
6. **Caution on per-weapon observational fight forecasts (§5.4) and tilted-pay "habit opponents" (§5.4 / Fork 6), and reject noisy drift on `z_head` (§5.4 / Fork 7).**

---

## 1. Where We Agree (Lock These In)

| Topic | Why Both Reviews Converge |
|---|---|
| **1. `3.0d` Frankenstein telemetry (§2)** | `CLAUDE_REVIEW.md`'s training-row numbers (`head2.cos = -0.51` between `hands` `13.54` and `head2` `14.11`; `slowplan` pushing `-5.59` *against* the enemy; `45.7%` of switches reverting within `2 s`; `90%` LG / `0%` RG frags) align 1-for-1 with `GEMINI_REVIEW.md`'s 200-game check audit (`93.53%` LG / `0.08%` RG frags). |
| **2. Typed row tables + `enemy` as a 1-row table (§4.2, §5.7)** | Representing `items`, `enemy`, `events` (and `zones`) as masked variable-length tables `[B, N_rows, F]` with shared per-kind encoders guarantees new candidates enter later with zero weight surgery. Treating `enemy` as a table that holds `1` row in `3.1` and can hold multiple forecast/cutoff rows later is an Improvement over a fixed 1-row slot—**adopt this**. |
| **3. Per-row `Brain` truth forecasts (§4.3, §5.4)** | Putting `Brain` predictions (`enemy seconds to item`, `item race outcome`, `5 s fight forecast`) directly onto each candidate row as data columns gives `Head` explicit forward consequences for every choice while keeping `Brain` strictly truth-trained (`Rule 11`). |
| **4. `64`-event perceived match log read by attention (§5.4, §5.5, §5.7)** | Both reviews independently picked a **`64`-row perceived event buffer** (`pickups`, `sightings`, `fight trades`, `frags` with timestamps) read via cross-attention by `Brain` and `Head`. `CLAUDE_REVIEW.md`'s design—using the `64`-event table purely to improve `Brain`'s existing truth forecasts rather than adding extra opponent-persona heads, and verifying it via **last-third vs. first-third match forecast error**—is clean, honest about the literature gap (§5.2), and minimal. **Adopt this.** |
| **5. `54`-way joint `Body` (`3x3x3x2`) -> `Weapon` -> `Aim` -> `Fire` (§3.2, §4, §5.7)** | Both reviews place `walk` inside the `54`-way joint `Body` categorical, put `Weapon (10)` after `Body` and before `Aim (61, 35)`, and `Fire (2)` last reading both played keys and drawn aim steps. |
| **6. Pre-build hygiene: `B-11` fix, `3.0d` measurements, faster share/value fade (§4.4, §4.6, §4.7)** | Fixing `checks/run.py` `seat_settings` (`CONTACT_FREE`, `WEAPON_OWN`), measuring `3.0d`'s un-Gumbelled target peakedness and target-conditioned hand divergence (minutes on CPU/GPU), and fading teacher value + `Head` share pulls faster than `Hands` execution pull are all sound. |

---

## 2. Where We Disagree (Detailed Analysis)

### 2.1 `Hands` Reading All Strategic Rows with Free 40 Hz Logits (§4.1, Fork 1) — **Disagree**

- **What `CLAUDE_REVIEW.md` proposes:** Instead of passing `Hands` a structured summary of `Head`'s choice, let `Hands` run 40 Hz attention over all strategic candidate rows with score `q_hands · k_i + log(head_share_i)`.
- **Why this breaks the hierarchy:**
  1. **Unbounded 40 Hz override:** Because `head_share_i` is a softmax probability (`> 0` everywhere), `log(head_share_i)` is finite (e.g., `0.70` vs. `0.05` is only a `2.64`-logit gap). A 40 Hz `Hands` query `q_hands · k_i` easily produces `±10` logits, allowing `Hands` to attend `95%` to Mega Health on the exact frame `Head` puts `70%` on Red Armor.
  2. **Two immediate consequences:**
     - `Head`'s shares stop telling the truth about where the bot is actually going (violating `CLAUDE.md` Rule 3 and `W-022`'s readability goal).
     - Because `Hands` ticks `8x` faster and gets direct 1-step motor gradients, `Hands` takes over target selection while `Head`'s shares flatten to uniform (`log(1/N) = constant`), turning the `1024`-unit `Head` into dead weight—the exact failure mode `CLAUDE_REVIEW.md` §5.9 (`line 353`) admits this change invites!
- **What solves `CLAUDE_REVIEW.md`'s three valid concerns cleanly without breaking `Head` authority:**
  - *Concern A (Opposite routes cancelling in a weighted average):* Pass `Hands` the weighted mix **plus explicit Top-1 and Top-2 row routes/shares** (ego-rotated every 25 ms frame) alongside `z_head` (`64` dims).
  - *Concern B (Aiming at a visible enemy while walking to Mega, or grabbing a nearby bubble off the path):* `Hands`'s 40 Hz sensory attention *already* reads **local perceptual tokens** (the seen enemy, incoming projectiles, and nearby small pickups within ~`250` units). Micro-aiming at an enemy in view or stepping `40` units onto a health bubble is a local 40 Hz sensorimotor action—it does **not** require giving `Hands` override authority over map-wide strategic routes.

---

### 2.2 Pulling Movement Keys on `"the enemy"` Row in Sight (§3.2 line 105) — **Disagree**

- **What `CLAUDE_REVIEW.md` missed in the telemetry:** §2 (`line 76`) cites `legs` gate and motor parameter norms (`0.20, 0.46`), which look tiny, and §3.2 keeps the proposal to pull movement keys on `"the enemy"` row everywhere.
- **Actual play magnitude (`docs/runs/3.0d/end_compare/own_hands/check.json:33466`):** In `3.0d`'s end check, `legs_add_contact` is **`39.50` RMS** (`38.5` in `W-076`), because `legs_unify.py:136` maps excluded movement/turn bins to `FLOOR = -10.0` log-probabilities scaled by `legs_gate(h)`. Whenever `"the enemy"` is `3.0d`'s active target in a fight, the legacy route-walker slams `39.5` RMS onto the keys to march him straight along shortest-path waypoints into `< 500 u` LG range.
- **Fix:** On `"the enemy"` row, pull `Body` movement keys **only while the enemy is out of view** (teaching blind chase navigation), and set movement KL pull to **`0` while the enemy is noticed in view** (pulling only `Aim`, `Fire`, and `Weapon`).

---

### 2.3 Weapon Blindness & Input Bugs in `game/` (§5.1 line 191) — **Disagree**

- **What `CLAUDE_REVIEW.md` claims:** *"Strategic rocket and rail use ... is mostly a result of where and when fights happen, not a weapon choice to be added."*
- **What reading `game/`'s input code reveals (`game/game_inputs_belief.py:16`, `game/inputs_groups.py:193, 264`):**
  - While geometry and opponents are necessary, `game/` currently imposes a **hard sensory blackout** whenever Lightning Gun is held (`82.1%` of in-view frames, `78.2%` of out-of-view frames):
    - `_in_rocket_aim` (`20` inputs: floor splash point under enemy, clear LOS to floor, flight time, wall behind enemy) = **`0.0` unless `weapon == RL`**.
    - `_splash_places` (`4` inputs: corner/ledge lip splash geometry on unseen enemy) = **`0.0` unless `weapon == RL`**.
    - `_in_lead` (`6` inputs: projectile intercept & flight time) = **`0.0` unless `weapon in {RL, PG}`**.
    - `_in_grenade_arc` (`6` inputs: low-arc aim error & `grenade reaches` flag) = **`0.0` unless `weapon == GL`**.
  - A network holding LG literally **cannot observe** that a rocket lip-splash or grenade bounce reaches an unseen enemy around a doorway until *after* switching weapons blind (`425 ms` dead time).
  - Separately, `SPEC.md:2587` documents a live code bug: `_in_where_the_brain_expects_the_enemy` converts `F.yaw` (already radians) through `np.radians()` twice, corrupting `6` future-position inputs.
- **Fix in `3.1`:** Compute RL/GL affordance inputs whenever the seat **owns RL / GL with ammo > 0** (keeping the `in-hand` zero mask strictly inside `teacher/`), add an explicit perceived `in_lg_range (<= 768 u)` flag on the `enemy` row, and drop the `6` broken simulator future-enemy columns in favor of `Brain`'s direct ego-rotated outputs.

---

### 2.4 Delaying `3.1` to Change the Hand / Aim Config First (§4.5, Fork 3) — **Disagree**

- **What `CLAUDE_REVIEW.md` recommends:** Settle/change the hand mechanics *before* `3.1` so `3.1` does not pull toward `3.0d`'s shaking turn logits (`5.30°` spread, `40%` fastest-bin mode).
- **Why this violates `W-043` and breaks the meld:**
  1. **Already decided by the owner (`W-043`):** The owner explicitly ruled that aim jitter does *not* block the meld because aim smoothness can be retrained cleanly under a revised hand config post-meld.
  2. **Hand mismatch breaks distillation:** `3.0d` trained under `aim_1.0`. As `3.0a vs. 2.2e` proved (`STATE.md`: `175–25` in own hand, `31–169` in the other's), changing the hand physics before `3.1` invalidates `3.0d`'s `61`-turn / `35`-pitch distributions (you cannot pull a student with Hand B toward a teacher acting for Hand A!) and breaks `BRIEF_3.1.md`'s core invariant (*"3.1 changes the network, not the game"*).
- **Right move:** Run `3.1` under `aim_1.0` as decided, **fade the KL pull on `turn` and `pitch` earlier** (e.g., by update `40–50`, alongside `Head` shares) with a `turn_spread` monitoring line on the card, and do the hand-physics adjustment cleanly on the unified student network after `teacher/` is gone.

---

### 2.5 Deferring `Where` (`zones`) to `3.4` and Adding a 5 Hz "Weapon Table" (§5.4, §5.6) — **Disagree**

1. **Order of `Where` (`zones`) vs. `3.3` Exploiters:**
   - `CLAUDE_REVIEW.md` §5.6 introduces Main Exploiters and rail/ambush opponents in `3.3`, while holding back the `Where` place table (`zones`) until `3.4`.
   - Without `Where` (`zones`), the `Head` in `3.2` and `3.3` is **still restricted to shortest-path routing directly onto item pads or directly into the enemy**—meaning it still cannot express *"hold high ground overlooking Red"*, *"take a `> 768 u` rail sightline"*, or *"cut off the doorway"*.
   - `game/zonemap.py` (`<= 24` zones) and `game/ways_between.py` already exist, and `BRIEF_3.1.md:78` already requires `3.1` to test a second weighing (`Where`) at zero effect. **Wire the `zone` table and masked `Where` pointer in `3.1`, and unmask `Where` in `3.2` alongside retiring `win_judge`**, so spatial staging is live *before* `3.3` exploiters turn up the heat.
2. **Reject the 5 Hz "Weapon Table" in `Head` (§5.4 line 267):**
   - Having `Head` output attention shares over a separate 9-row Weapon Table at `5 Hz` while `Hands` outputs `weapon_key (10)` logits at `40 Hz` creates two competing weapon choosers at different timescales (repeating the old `head2.wsc` design).
   - A continuous `z_head` (`64` dims) wired directly into `Hands`'s GRU and post-GRU action trunk lets `Head` signal tactical weapon posture ("stage rail angle", "silent rocket ambush") while leaving exact frame-level swap timing (`425 ms` behind cover) to `Hands`'s single `weapon_key (10)` head.

---

### 2.6 Per-Weapon Passive Fight Forecasts, Tilted-Pay Opponents & Noisy `z_head` Drift (§5.4, Forks 6 & 7)

1. **Observational bias in "5 s fight forecast per weapon owned" (§5.4 line 247):**
   - Training a passive truth readout `E[fight outcome | weapon_in_hand = w]` on rollout data suffers from both **extreme sample starvation** (`RG` is held `0.25%`–`0.32%` of frames) and **selection confounding** (e.g., `MG`/`SG` are held mainly when starved after respawn, so passive truth regression learns *"holding MG predicts dying"* rather than counterfactual weapon strength).
   - **Cleaner fix:** Keep the `enemy`-row `5 s` fight forecast **weapon-agnostic** (conditioned on both players' believed stacks, loadouts owned, positions, and elevation/range), and let `Hands` + `Head` learn *counterfactual* weapon value through **on-policy PPO actions** once RL/GL sensory inputs are ungated and `Where` zones open `> 768 u` / doorway engagements.
2. **Tilted-pay "habit opponents" (§5.4 line 288, Fork 6):**
   - Remember that `settings/game.toml:230` *already* has `RAIL_FAR_PAY = 0.20` and still shoots `0.02` rails/min; tilting pay harder risks creating suicidal caricature bots that throw matches to farm weapon bonuses.
   - **Priority:** Rely primarily on **frozen generational checkpoints** + **pure-win Main / Minimax Exploiters** (which only adopt rail, trap, or rush habits when those habits *actually win games* against the main agent). Keep mildly tilted-pay opponents purely as optional **evaluation/probe sparring partners** to test `Brain` adaptation readouts.
3. **Slow random lean on `z_head` (§5.4 line 278, Fork 7):**
   - Agree with `CLAUDE_REVIEW.md` **not** to build or open this now—and recommend dropping it altogether. `z_head` is a deterministic, differentiable latent (`Hands` PPO gradients backpropagate straight through `z_head` into `Head`). Injecting random Ornstein-Uhlenbeck drift into a deterministic communication channel without turning `Head` into a stochastic variational policy (`FTW` KL-posterior) teaches `Hands` to treat `z_head` as noisy and ignore it, while violating `W-022`.

---

## 3. Side-by-Side Ruling on `CLAUDE_REVIEW.md` §6's Seven Forks (Plus Three Missing Code Calls)

| Fork | `CLAUDE_REVIEW.md` Call | My Call | Reason in One Line |
|---|---|---|---|
| **Fork 1:** `Hands` read all rows with free 40 Hz logits vs. `Head` Goal Packet | `Hands` read rows | **Keep `Head` Goal Packet (weighted mix + Top-1/Top-2 routes/shares + `z_head`); 40 Hz `Hands` attention on local sensory entities only** | Prevents 40 Hz `Hands` logits from overriding `Head` shares and flattening `Head` into a passenger (§5.9). |
| **Fork 2:** `Brain` answers per row from `3.1` on (with `enemy` as a 1-row table) | Yes | **Agree — Yes** | Zero-meld extensibility for per-item race leads, `5 s` fight forecasts, and future enemy cutoff rows. |
| **Fork 3:** Fix hand/aim shake *before* `3.1` vs. carry `aim_1.0` into `3.1` | Fix before `3.1` | **Disagree — Carry `aim_1.0` into `3.1` (`W-043`), fade `turn`/`pitch` KL pull early, fix hand post-meld** | Changing hand physics before `3.1` breaks teacher logit calibration and violates `W-043` & *"3.1 changes the network, not the game"*. |
| **Fork 4:** Run the two measurements on `3.0d`'s end (`peakedness`, `target sensitivity`) | Go | **Agree — Go** (plus fix `B-11` `seat_settings` before `3.1` checks) | Fast, cheap verification of teacher signal sharpness under Rule 3 & Rule 10. |
| **Fork 5:** `3.3` opens opponents + event-driven forecasts together (in GPU turns) | Yes | **Agree on pairing opponents + adaptation, AFTER `Where` (`zones`) opens in `3.2`** | Give `Head` spatial `Where` zones in `3.2` (with judge deletion) *before* throwing `3.3` exploiters at it. |
| **Fork 6:** Tilted-pay habit opponents allowed? | Ask owner | **Use pure-win Main/Minimax Exploiters for training; reserve tilted-pay bots for diagnostic adaptation checks only** | Pure-win exploiters find real winning counter-strategies (`> 768 u` rail, traps) rather than reward-farming caricatures. |
| **Fork 7:** Slow random lean on `z_head` (breaks `W-022` wording) | Do not decide now | **Reject (keep `z_head` deterministic & differentiable)** | Random noise on a differentiable latent channel corrupts `Head -> Hands` communication rather than exploring cleanly. |
| **Code Call A** *(missed in `CLAUDE_REVIEW`)*: Enemy-row movement pull in sight | Pull everywhere (§3.2) | **Pull movement on `"the enemy"` ONLY out of sight; `0` movement pull in view** | `3.0d`'s `legs` branch still pushes `39.5` RMS in contact (`check.json:33466`), teaching blind W-key rushing. |
| **Code Call B** *(missed in `CLAUDE_REVIEW`)*: `36` weapon-gated RL/GL inputs & `double-radians` bug | Not read | **Ungate RL/GL affordances to `owns weapon with ammo` in `3.1`; drop broken simulator `ahead` cols** | Removes the `82%`-of-match sensory blackout on rocket splash/lip/grenade arcs while holding LG. |
| **Code Call C** *(missed in `CLAUDE_REVIEW`)*: `z_head` starvation & 5 Hz Weapon Table | Add 5 Hz Weapon Table in `3.4` | **No Weapon Table; wire `64`-dim `z_head` to BOTH `Hands` GRU input and post-GRU action trunk in `3.1`** | Direct 1-hop PPO gradient keeps `z_head` alive during distillation and drives weapon staging without a second weapon head. |

---

## 4. Recommended Unified Roadmap (Merging the Best of Both Reviews)

1. **Pre-3.1 Prep (Minutes):** Fix `B-11` (`checks/run.py` `seat_settings`); measure `3.0d`'s un-Gumbelled target peakedness and target-conditioned hand divergence; write and approve the `brain`, `head`, `hands`, and `critic` pages.
2. **3.1 — The Meld (Same Game, Same `aim_1.0` Hand, Same Pay):**
   - **Tables & Events:** Variable-length masked tables for `items` (all pads), `enemy` (`1` row now), `zones` (`<= 24` from `zonemap.py`), and `64`-row `perceived_events`; RL/GL affordances ungated whenever owned; `64/s` key budget dropped.
   - **Brain (`512`, 5 Hz, truth-only, pre-trained on `3.0d` games):** Cross-attends over tables + `64`-event ring; outputs global beliefs (with HP/Armor quantiles) **plus per-row forecast columns** (item race times, weapon-agnostic `5 s` fight forecast).
   - **Head (`1024`, 5 Hz):** Entity self-attention + event cross-attention -> `LayerNorm` GRU -> `What` shares + `Where` shares (**`zones` masked out in `3.1`**) + deterministic `64`-dim `z_head`.
   - **Hands (`512`, 40 Hz):** Reads Goal Packet (`mix + Top-1/2 routes & shares + z_head` into GRU *and* action trunk) + local sensory attention; outputs `Body (54) -> Weapon (10) + Lift (2) -> Aim (61, 35) -> Fire (2)`.
   - **Critic (Truth-only):** Multi-head truth critic (`items`, `fight`, `judge`, plus shadow `win_result` at `gamma = 1.0`).
   - **Fades:** Value pull `-> 0` at ~`u25`; `Head` shares + `turn`/`pitch` pull `-> 0` at ~`u50`; remaining `Hands` pull `-> 0` at ~`u80–100` (with `0` in-view movement pull on `"the enemy"`), followed by pure-pay updates.
3. **3.2 — Real Duel Pay & Spatial Staging (`What + Where`):** Delete `win_judge`, `RAIL_FAR_PAY`, and `STACK_BARE`; switch to terminal `win_result` via `Critic` + net stack-difference item pay; **unmask `Where` over `zones`** (zero surgery).
4. **3.3 — Opponents & In-Context Adaptation:** Add **Main / Minimax Exploiters** (in GPU turns) + frozen generational league; verify `Brain` adaptation via last-third vs. first-third match forecast error (and cross-game persistence `B-1`).
5. **3.4 — Clean Hand / Aim Retrain:** Fix `aim_1.0` bang-bang `±30°` filter overdrive on the unified network (`W-043`).
