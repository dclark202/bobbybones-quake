# 3.0d Review (Gemini)

**Reviewed:** 2026-12-07 against `CARD.md`, `DETAILS.md`, `EVIDENCE.md`, `REVIEW.md`, `dice_model.py`, `docs/design/FIGHT_PLAN.md`, `docs/design/MELD.md`, `docs/design/STRATEGY_PLAN.md`, `docs/research/AIM.md`, `CLAUDE.md`, and the unread code paths flagged in `REVIEW.md` on branches `carry` (`game/*.py`, `settings/game.toml`) and `carry-trainer` (`teacher/train/trainer30.py`, `settings/train30.toml`), plus map assets under `data/game/repo/`.

---

## Executive Verdict

`CARD.md` has the right high-level instinct: **Body → Aim → Fire** as a single causal choice, giving **"the enemy"** a real route, removing the bolted movement network's push during fights, and dropping pro holding places are all clean, principled improvements.

However, reading the unread code paths flagged in `REVIEW.md` uncovered **one major root-cause miss** that directly threatens 3.0d's headline goal ("he fights by choice"), **one outright misreading of the pay code (Section F)**, and **four concrete design/implementation issues** that should be fixed before building:

1. **The target chooser (`head2` + `hands_g`, norm `19.54`) receives ZERO direct combat reward (`frag`, `death`, `dmg_dealt`, `dmg_taken`).** Fixing routes (A1) and movement interference (A2) gives him the *means* to fight, but unless `head2` actually receives combat pay (`pay4[:, 1]`), the target chooser still has almost no reward gradient to pick "the enemy" over walking near Mega and Red Armor.
2. **Section F misidentified `BIG_PICK_SEQ` (`big_order`).** In code, `BIG_PICK_SEQ` is **not** a reward for taking big items in order / cycling items—it is a one-time-per-life reward for picking up your 1st, 2nd, and 3rd big **weapons (RL, LG, RG)**. Don't delete it under a false premise; replace Section F with fixing `head2`'s reward split.
3. **Cut C3 (the 4 counterfactual 100 ms physics lookahead inputs).** Redundant with C1 + C2 + distance + `on_ground`, approximate (ignores walls, ramps, and forward/back), and creates simulator-vs-server drift risk for the live Quake Live plugin. Keep C1 + C2 + C4.
4. **Smooth A2's 2-second cliff.** Multiplying `legs_door` (norm `8.71`), `legs_gate`, and `legs_motor` by a hard `0/1` step at `CONTACT_S = 2.0 s` snaps his legs and GRU input behind pillars and blocks route-chasing for 2 full seconds when an enemy flees. Use a smooth linear recovery after losing sight (`clip(time_since_seen / CONTACT_S, 0, 1)`), which is still exact `0` while the enemy is visible.
5. **Three concrete build catches in B (Body → Aim → Fire):** draw `walk` alongside `body` before computing "the body that will play" (`crouch` and `walk` share the Little finger); widen `KEY_SETS` bitmask storage beyond `64 + 3-bit` for 27-way body masks and keep body entropy bonus at `0`; slim down the oversized 128-unit Fire residual MLP and ensure only the final linear layer is zero-initialized.
6. **Watch two cracks in D (127 ms correlated aim dice):** because he observes his true view angle and hand speed with 0 ms delay, the GRU can infer the lean `z_t` on frame `t+1` and counter-steer its logits instead of narrowing them; and over half of 3.0c's view shake (`1.23` vs `0.52`) is bang-bang `±30°` mode flipping (filter overdrive), which narrow odds alone do not prevent. Keep the dial (capped at 127 ms), and add a direct counter-steering readout.

---

## Point-by-Point Attack on `REVIEW.md` Claims

### Claim 1: "He does not choose the enemy because the choice is useless and his legs are not his in a fight" (and Card Section F)

- **Code facts that contradict the card's diagnosis:**
  1. **Target selection is structurally blind to direct combat reward.**
     - In `teacher/train/trainer30.py` (lines `7211–7214`, `7329–7365`, `7449`) and `settings/train30.toml` (`head2_add = 1`, `head2_pg = 1.0`, `h2_pg = 1.0`): `H2ADD` sets `c_ = min(1.0, head2_pg * h2_pg) = 1.0` and subtracts `c_ * (lt_ - lt_.detach())` from the hands' `lp`. That removes **100%** of the hands' PPO gradient (which sees full reward including `frag`, `death`, `dmg_dealt`, `dmg_taken`) from the 17 target logits.
     - Instead, **100%** of the gradient into `hands_g` and `head2.target` (combined centered L2 norm `19.54`) comes from `pg2_` via `ADV_H` trained on `b_hr`.
     - Look at `trainer30.py` lines `4612`, `4648`, `5612–5617`:
       - `h2cpg_ = 0.0`, `b_hrc = None`.
       - `b_hr[t] = pay4_[:, 0].float() + float(a.win_scale_items) * pay4_[:, 2].float()` (`settings/train30.toml:109` confirms `head2_pay = "items_win"`).
       - Under `FIGHT_SPLIT=22c` (`fight22.py` 19–61), `pay4[:, 0]` is **items only** (MH/RA/YA/other points, `big_order`, `item_decay`, `stack_keep`, `rail_far`), `pay4[:, 1]` is **fight** (`dmg_dealt`, `dmg_taken`, `frag`, `death`), and `pay4[:, 2]` is **win** (`0.33 * win_judge` delta).
     - Therefore, **the main target chooser receives ZERO direct reward for damage dealt, damage taken, frags, or deaths.**
  2. **The judge (`win_judge.py`) actively pays just for walking toward Mega and Red Armor.**
     - In `settings/game.toml:204–205`, `JUDGE_PAY = true` and `JUDGE_ITEMS = "docs/runs/2.2/2.2b/items_22b.json"`.
     - `win_judge.py`'s `items_term` adds `sum_{MH, RA} K_j * exp(-tsp / horizon) * [p * gain_a - (1 - p) * gain_b]`, where `p = eps + (1 - 2 * eps) * sigmoid((walk_b - walk_a) / (tau0 + tau1 * tsp))`. Walking closer to upcoming MH/RA immediately raises `wh_raw`, which pays `head2` continuously through `pay4[:, 2]` (`0.33 * wh_raw`) *on top* of `pay4[:, 0]`'s zero-sum pickup points (`0.004/pt` up to 100, `0.002/pt` above 100, `game_step.py:288–305`; note `ITEM_FLAT` is bypassed when `ITEM_PT_LO > 0`).
  3. **`fight.lever` cannot realistically outvote `head2` + `slowplan`.**
     - The *only* part of target choice that sees `pay4[:, 1]` (`fight`) is `fight.lever` (`FN`), which adds a single scalar (average `|lva| = 0.45`, trained with `h2_l2 = 0.01` weight decay) to column 8 (`EN_INTENT`).
     - Meanwhile, `slowplan` adds `pull_vec = 2.0 * log(max(slowplan_odds_2s, 0.01))` (`trainer30.py:5224–5295`). For a 3.6%-share target (`"the enemy"`), `2 * log(0.036) = -6.65`—a self-reinforcing inertia penalty more than **14× larger** than `fight.lever`'s `0.45`!
     - On top of that, target logits are credited on `lv` (every 8-frame reading where `live > 0`), and `HD_["g"]` keeps Gumbel noise across trips (`trainer30.py:5347–5376, 7331`).
  4. **Section F misread `big_order` / `BIG_PICK_SEQ`.**
     - `CARD.md` assumes `big_order` (2.4% of pay) rewards "taking the big items in order" (item cycling) and proposes deleting it.
     - Actual code (`game/game_pay.py:813–828`, `game/game_step.py:271–279, 318`, `game/game_weapons.py:62–71`): `BIG_PICK_SEQ = (0.10, 0.06, 0.05)` pays once per life for acquiring your 1st, 2nd, and 3rd **big weapon (`RL`, `LG`, `RG`)** (zero-sum with `SMALL_ZERO = true`), and `game_step.py:318` books that weapon pay under the name `"big_order"`. It has nothing to do with Mega/Red cycling.

- **What to do instead:**
  1. **Keep `BIG_PICK_SEQ` as-is** (do not delete it thinking it's an item-cycling pay).
  2. **Give `head2` direct combat reward (`pay4[:, 1]`) in 3.0d.** `trainer30.py:4612, 5613–5615` already has the exact hook (`h2cpg_` / `b_hrc`) for mixing `pay4[:, 1]` into `b_hr`:
     - Cleanest design: feed `head2` the full reward (`b_hr = pay4[:, 0] + pay4[:, 1] + win_scale_items * pay4[:, 2]`, i.e. `h2cpg_ = 1.0`, either immediately at update 0 or ramped `0 → 1` over updates 0–10 so `head2.v` recalibrates smoothly).
     - Verify `h2_choice_warm` (`settings/train30.toml:74`, `trainer30.py:7449`) does **not** accidentally freeze `head2` for the first 10 updates if the update counter resets on 3.0d's start (`UPD_DONE0` should carry over, or explicitly set `h2_choice_warm = 0`).
  3. **Watch `slowplan`'s inertia on `"the enemy"`:** Because `slowplan` trains online on his own target distribution (`pull_vec = 2 * log(p)`), once `head2` sees combat reward and starts raising `"the enemy"` logits, `slowplan` will adapt—*unless* `-6.65` suppresses exploration on `"the enemy"` too hard early on. Monitor `pull_vec` on `EN_INTENT` and `head2.target` vs `fight.lever` magnitudes in the check readouts; if `EN_INTENT` share stays stuck below 10% at update 20 despite positive combat advantage, `slowplan`'s pull weight (`PULL_G = 2.0`) is the next bottleneck.

---

### Claim 2: A1's Cost & Fight Options (`_trip_goal`, `_cmb_points`, standing points)

- **Code facts:**
  1. **Standing-point counts per map are small** (read from `data/game/repo/sim/order_maps/*.npz` and `nav_*_sim.json`):
     - `toxicity`: 849 · `aerowalk`: 906 · `hektik`: 1,095 · `bloodrun`: 1,185 · `lostworld`: 1,272 · `cure`: 1,566 · `campgrounds`: 1,643 · `battleforged`: 1,667 · `furiousheights`: 1,703 · `sinister`: 1,827.
  2. **All-pairs storage is tiny and O(1) at runtime.**
     - For `N <= 1,827`, an exact all-pairs `RouteField` table storing `T[N, N]` (`float16`, seconds) + `next[N, N]` (`int16`, first-step node index) is only **~3–13 MB per map** (~80 MB across all 10 maps). Precomputing once per map and caching on disk is far faster and cleaner than running on-the-fly Dijkstra per enemy belief change across batched rollout environments, and directly powers 3.1's enemy row.
  3. **Important build warning — do NOT reuse `order_maps/*.npz`'s `walk_t`.**
     - `self.om` (`order_maps/<map>.npz`) already contains `[N, N]` `walk_t` and bitpacked `vis`, **but `walk_t` is plain walking only** (no teleporters, jump pads, or `JUMP_OPEN` jump shortcuts). Build the cached all-pairs table from `RouteField`'s full reverse graph (`radj` with teleporters, pads, and `JUMP_OPEN`), matching item routes 1:1.
  4. **Fight options (`_cmb_points`, `FIGHT`) are already dead in 3.0c.**
     - `trainer30.py:2990` asserts `fightnet_.is_lever(FL) == True`, `FQ_F = None` (`5370`), `FG_ASK` is never written (`5381`), so `cmb_k` is `0` everywhere and `_cmb_points()` returns immediately (`game_targets.py:434+`). Nothing in 3.0c uses fight-option points to overwrite `_bel_src("hunt")`, so A1 does not need special handling for them (just confirm `cmb_k == 0` stays asserted).
  5. **Check `note_hunt` (`game_senses.py:1046–1056`).**
     - Seeing the enemy currently sets `intent_arr = True` and `intent_done = True`, which marks the hunt trip "complete" as soon as the enemy enters view—triggering `HD_["g"]` to redraw target Gumbel noise on the next reading! With A1, verify whether marking `intent_done = True` on first sight immediately causes him to abandon `"the enemy"` mid-fight for an item. In a real fight, seeing the enemy is the *start* of the engagement, not the end of the hunt.

---

### Claim 3: A2's Switch (`LEGS_IN_CONTACT`, `CONTACT_S = 2.0 s`, and `legs_door`)

- **Code facts (`trainer30.py:1514–1565`):**
  - `uni_parts_full` computes `ok = LU_.t_way(xl)` (`0` or `1`) and scales `legs_door` (`dadd = self.legs_door(h2) * ok`, weight norm `8.71` added directly to the fast GRU input `ein_`), `legs_gate`, and `legs_motor` (`mv_ * ok`, added to `fwd, strafe, vert, turn, walk, zoom` logits, with unmapped `crouch` floored at `-10 * gate`).
  - Because `legs_door` already switches by `ok`, zeroing it is not completely foreign to the GRU—**but** in 3.0c `ok` is almost always `1` during fights (because he always has an item route), so the GRU relies on `legs_door` continuously in contact.
- **Two problems with a hard `CONTACT_S = 2.0 s` step cutoff:**
  1. **Pillar-peek snap:** Every time an enemy ducks behind cover for `2.02 s`, `legs_door` (norm `8.71`), `legs_gate`, and `legs_motor` jump instantaneously from `0%` to `100%`, yanking his legs and mouse toward his route mid-duel.
  2. **Blind chase gap:** Conversely, if he is chasing a weak enemy who ducks around a corner or hits a teleporter, his route-follower stays completely off for 2 full seconds right when he needs pathing to pursue.
- **What to do instead:**
  - Replace the hard 2-second step with a **smooth linear release after losing sight**:
    - Let `contact_fade = clip(time_since_seen / CONTACT_S, 0.0, 1.0)` (so `0.0` on every frame the enemy is visible, linearly ramping back to `1.0` over `2.0 s` out of sight).
    - Combine with the update 0→25 schedule dial `ramp` (`1.0 → 0.0`):
      `mult = ramp + (1.0 - ramp) * contact_fade`.
  - Why this is strictly better:
    - Still **exact `0.0`** on every frame the enemy is in view (satisfies R1 completely).
    - Eliminates the `t = 2.0 s` cliff on `legs_door` (norm `8.71`) and motor logits.
    - Gives smooth route assistance back immediately if the enemy breaks contact and flees.
  - Also verify in `game_keys.py:162–164` that `self.legs_on` is `False` under `NO_SWITCH 1` (it is, so `_key_sets` isn't masked out—worth a quick unit test).

---

### Claim 4: B — Joint Body → Aim → Fire

The causal order **Body → Aim(played body) → Fire(played body, drawn aim)** is physically and RL-theoretically sound:
- **Order is right:** Body determines your own screen-slide velocity this frame; Aim uses that efference copy to pick yaw/pitch; Fire sees where the crosshair is actually moving before pulling the trigger.
- **No information leak:** Reading "the body that will play" after finger holds is pure proprioception / efference copy—a human knows which keys their fingers are holding or pressing right now.
- **`JUMP_EVERY` is safe here:** Verified in `game_keys.py:21–30` and `settings/game.toml`: `KEY_EVERY = 1` makes `reads_keys` `True` on every frame, so `read_between` (`JumpCat` code `3`) never fires. Assert `KEY_EVERY == 1` alongside the joint body head.

**Four concrete build catches from `game/game_keys.py` and `trainer30.py`:**

1. **Draw `walk` with `body` BEFORE computing "the body that will play."**
   - In `game/game_keys.py:103–109`, `crouch` and `walk` share the **Little finger** (`act(LITTLE, ...)` runs crouch first, then walk; if crouch acts, `ready[:, LITTLE]` becomes `False` and `walk` is blocked). And `walk_no_jump` (`game_keys.py:144`) couples `walk` with `jump`.
   - Therefore, step 2 must draw both `body (27)` and `walk (2)` before calling the pure preview helper of `_fingers` to obtain the 11-number "body that will play" for Aim.
2. **Update `KEY_SETS` encoding for 27-way body masks and keep body entropy bonus = 0.**
   - Currently `trainer30.py:1636–1647` packs per-axis 3-bit masks into `KS_CODE (64) + bitmask`, and `game_keys.py:130–165` varies one independent column at a time.
   - Over a 27-way joint `body` output:
     - When one finger is locked (e.g., `fwd` locked, `strafe` and `vert` free), **3 of the 27 combinations** play identically; when `jump` and `crouch` are both pressed, `jump` wins (`game_keys.py:124`); when `left` and `right` are both held, they cancel (`123`).
     - Computing the exact 27-bit equivalence mask requires running the pure `_fingers` preview on the 27 body combos (with drawn `walk` fixed) from `fingers_before`, and storing a 27-bit `int32`/`int64` mask (not packed into `64 + bits` with small shifts, or keep `KS_CODE = 64` using `int64` where `27` bits easily fit in `int64`, just verifying no `int8`/`uint8`/`clamp` truncation anywhere in rollout buffers!).
     - **Entropy bonus:** Do **not** put a width/entropy bonus on `body` (3.0c already has `0` on `fwd`/`strafe`, and only had it on `vertical`). Paying entropy on a 27-way head when 1 of 3 fingers is locked creates gradient pushing probability mass among equivalent locked states (`head_masks` only zeros entropy when *all* bits are set). Keep body entropy weight `0`.
3. **Slim the new residual MLPs and verify initialization + scaling.**
   - `DETAILS.md` line 71 proposes two 128-unit hidden MLPs: `(512 + 11) → 128 → 96` for Aim (~79k params) and `(512 + 13) → 128 → 2` for Fire (~67k params).
   - 67k cold-start parameters for a 2-output binary Fire residual is oversized for a short-to-medium run. Use **64 hidden units for Aim** and **32–64 hidden units for Fire** (or bilinear/small MLP).
   - **Init check:** Ensure **only the final linear layer (`W2, b2`) is zero-initialized**, while the hidden layer (`W1, b1`) uses standard Kaiming/Xavier initialization! If `W1` were zeroed too, gradients would be identically zero at a saddle point. With `W1` standard-init and `W2 = 0`, `dL/dW2` is non-zero on step 1, and `W1` begins learning on step 2.
   - **Aim-to-Fire input scaling:** Passing raw `deg/frame` spans `[-60, +60]` across nonlinear bins. Pass both `deg / 10.0` and `tanh(deg / 5.0)` (4 numbers for yaw+pitch instead of 2) so the Fire residual easily separates a `0.5°` tracking tick from a `15°` flick.
4. **Update `MELD.md` §3.3 for 3.1 alignment.**
   - When 3.0d becomes 3.1's teacher, 3.1's student must share the same **Body(27) → Aim → Fire** structure (already planned in `FIGHT_PLAN.md` §5), and the meld's KL pull on teacher `Aim` and `Fire` must evaluate the teacher conditioned on the **student's played body (and drawn aim)**—not the teacher's independently drawn body. This is clean and exact, just make sure `MELD.md` is updated alongside 3.0d.

---

### Claim 5: D — Correlated Aim Dice (`AIM_DICE_MEMORY_MS = 127 ms`)

The idea—Ornstein-Uhlenbeck quantile sampling (`z_t = r * z_{t-1} + sqrt(1 - r^2) * eps_t`, `u_t = Phi(z_t)`) to expose wide, two-sided turn odds to the hand instead of letting the low-pass filter average them away—is clever, cheap, and reversible. Because it ramps `0 → 127 ms` over 25 updates and has clear update-40 alarms, it is worth testing.

**However, be clear-eyed about three real cracks in the bet:**

1. **The GRU can observe `z_t` on frame `t+1` and counter-steer instead of narrowing.**
   - Per `docs/research/AIM.md` (lines 85–87), his inputs give him his **true current view angle and noise-free hand output with 0 ms delay**.
   - One frame after `z_t` pulls his turn step right of center, the GRU sees the exact step that played, can infer `z_t` directly, and knows `E[z_{t+1} | z_t] = 0.821 * z_t`.
   - Instead of narrowing its distribution, the network can learn to **shift its next-frame logit mean opposite to `z_t`** to cancel the drift—increasing logit wobble and burning GRU capacity fighting its own dice.
   - **Required readout:** Measure `corr(z_t, mean(turn_dist_{t+1}))` in contact at every check. If this becomes noticeably negative (e.g., `< -0.15`), he is counter-steering the dice rather than narrowing his odds.
2. **More than half of 3.0c's shake is bang-bang mode flipping, not sampling spread.**
   - Even `DETAILS.md` (line 46) notes that fresh-dice bell-shaped sampling at `spread = 4.65` only accounts for `0.52°/frame` of view-speed change, whereas 3.0c measures `1.23°/frame`. And on **29% of frames**, the single **most likely bin** is the fastest step (`±30°/frame`)!
   - Why? Under `aim_1.0` (`dice_model.py:24–28`: 75% inertia + 4 Hz filter opening by `0.5 Hz` per `deg/frame`), slamming `±30°` for 1–2 frames genuinely punches through the filter faster on reversals than sending smooth `3°` steps.
   - Correlated dice explicitly lets his step jump on the same frame whenever his odds move (`DETAILS.md` §1.4). So a **narrow** distribution that flips its mode `+30° ↔ -30°` every 2–3 frames completely bypasses the dice! If turn spread drops below `2°` while view-speed change stays above `1.0°/frame`, that proves the remaining root cause is **filter overdrive under discrete velocity bins**, not sampling variance.
3. **PPO credit-assignment variance & memory length (`127 ms` vs `227 ms`).**
   - Scoring correlated draws (`r = 0.821`, autocorrelation time ~5 frames) as i.i.d. in PPO is unbiased in expectation for pushing down bad tails, *but* inflates the effective gradient variance of the turn/pitch heads by ~**5–8×** relative to independent heads (5 consecutive frames share roughly 1 random draw yet contribute 5 full log-prob gradients).
   - **Do NOT raise memory to `227 ms`** (adding 100 ms reaction time). Longer memory multiplies that gradient-variance inflation and strongly increases the risk of 3.0b-style lightning-gun abandonment (where LG shots/min collapsed from 180 to 38). `127 ms` (or even `80–127 ms`) is the upper bound to try here.
   - Also check `unify.first_err` / `LP_PX`: because the marginal distribution on each frame is still exact (`u_t ~ Uniform(0, 1)`), recomputing `log pi(a_t | s_t)` in the proximal pass and PPO epochs matches the played marginal odds to floating-point precision—just remember `b_logp` must store the exact conditional `log pi(turn_t | s_t, body_played_t)` (and `fire_t | s_t, body_played_t, aim_t`), not anything depending on `z_t`.

---

### Claim 6: C3 — "What Each Key Would Do" (4 Counterfactual Physics Inputs)

- **Verdict: Cut C3 (4 inputs). Keep C1 (4), C2 (3), and C4 (2) = 9 new inputs.**
- **Why C3 should be cut:**
  1. **Redundant with C1 + C2:** Given enemy distance `d`, his own current sideways angular slide (C1 #2), his own sideways speed (C2 #5), and `on_ground` / `time_until_landing` (C2 #7), the angular slide 100 ms from now under strafe left/none/right is a simple smooth function of `1/d` and ground vs. air acceleration. A 512-unit GRU plus the new joint Body → Aim MLP can learn this directly without hand-baked rollouts.
  2. **Approximate & fragile:** Computing "slide 100 ms from now if he holds strafe left/none/right" ignores walls, stairs, ramps, knockback, and forward/back coupling.
  3. **Simulator-vs-server maintenance burden (CLAUDE.md Rule 9):** Embedding 4 mini Quake movement lookahead rollouts inside the observation builder means maintaining exact mirror physics code inside the live Quake Live server plugin forever for negligible gain.
- **Why C1, C2, and C4 are keepers:**
  - **C1 (4):** Enemy vs. own angular slide (yaw & pitch, in `deg/frame`) puts enemy motion and self-motion in the exact units of aim, cleanly separated by reaction delay vs. current proprioception.
  - **C2 (3):** Relative sideways speed, closing speed, and `time_to_land` directly inform mirroring, range control, and learning not to jump unnecessarily in hitscan fights.
  - **C4 (2):** Live hearing closing speed + "no trend yet" flag (already decided, W-042/W-046).

---

### Claim 7: A3 (Holding Places Out) and F (Order Pay Cut) in 3.0d vs. the Meld

- **A3 (Drop the 8 pro holding places): Keep in 3.0d.**
  - Removing 8 targets that take 12.4% of 3.0c's time, violate Rule 13, and do not exist in 3.1 makes 3.0d a strictly cleaner teacher at almost zero code cost (mask logits before softmax).
  - **Build check:** Make sure `slowplan` (`pull_vec`) is also renormalized over the 9 kept targets so probability mass doesn't leak onto the 8 masked holding places.
- **F (Cut `big_order` / `BIG_PICK_SEQ`): Drop as written; replace with fixing `head2` combat pay.**
  - As shown under Claim 1, `BIG_PICK_SEQ` is weapon pickup pay (`RL/LG/RG`), not item cycling. The real pay distortion holding back fighting is `head2` receiving `items + win` with zero `fight` pay (`pay4[:, 1]`).

---

### Claim 8: "Too Much at Once"

- Grouping **A1 + A2 (smoothed) + A3 + B + C (minus C3) + D + E + `head2` combat pay** is **reasonable as one run** under CLAUDE.md Rule 5 ("changes he proposes as a unit open together, big enough to change behaviour")—provided we keep the run disciplined and clean.
- **Why the readouts can still separate the effects:**
  - *Did fighting intent wake up?* → `"the enemy"` share (all / ahead / in contact), `head2` vs `fight.lever` logit share on `EN_INTENT`, frags within 10 s of enemy-targeted contact.
  - *Did body+aim+fire coupling learn?* → new residual weight norms (B2, B3, C), KL divergence of 27-way body from factored product of 3 keys, strafe-mirroring share, air/crouch hit rate vs. standing.
  - *Did correlated dice narrow spread without breaking LG?* → turn spread, two-sided mass, `±30°` mode share, view-speed change `p50/p90`, LG hit rate & shots/min, and the new `corr(z_t, next_turn_mean)` counter-steering check.
- **One timing safeguard:** Since 3.0d is also the **POC for the carried trainer (W-045)**, run the W-045 identical-two-updates proof *first* (before layering 3.0d's edits on top) so any trainer carry bug is 100% isolated from 3.0d's model changes. (`CARD.md` "Before the start" #1 already lists this—keep it strictly enforced.)

---

### Claim 9: What 3.0d Cannot Do (and Whether Anything Post-Meld Is Needed Now)

Even with `head2` fixed to see combat pay, three structural limits remain until 3.1+ (none of which require delaying 3.0d, but expectations should be calibrated honestly):

1. **`win_judge` (`JUDGE_PAY = true`) still pays continuously for stack & walking toward MH/RA (`items_term`).**
   - Because the owner decided the judge stays through 3.1 until the truth-seeing critic replaces it, 3.0d will still value item timing strongly—which is actually desirable in Quake Live duel! Success in 3.0d means **converting stack leads into deliberate hunts and cleaner fights**, not ignoring Mega/Red.
2. **The target chooser is still a multi-part sum (`hands_g + head2 + slowplan + fight.lever`) with kept Gumbel noise.**
   - Fixing `head2`'s missing combat pay is enough to test whether the old stack can learn to hunt when hunting works; fully replacing the multi-part sum + Gumbel hold belongs in 3.1 (the meld), as planned.
3. **Self-play between two collectors + opponent diversity.**
   - Wait for post-meld league/exploiter opponents to force anti-collector counterplay. In 3.0d, once hunting actually pays and works, whichever seat hunts effectively with a stack advantage should already beat passive 3.0c in checks.
4. **Bonus finding for `MELD.md` §8.2 (open item):**
   - `MELD.md` asked whether `game_pay.py:325` (contest pay reading the enemy's drawn target) pays in 3.0c. Confirmed from `settings/game.toml:179–181`: `CONTEST_W = 0.0` and `CEDE_W = 0.0` in 3.0c's end, so that pay line pays **0.0** and does not block removing the enemy's target in 3.1.

---

## Recommendations on the Four Owner Forks (`CARD.md` Bottom)

| Fork | Recommendation | Rationale |
|---|---|---|
| **1. Dice memory `127 ms` & 25-update ramp** | **Yes, capped at `127 ms`** | Low-risk reversible dial. Do not increase to ~227 ms (raises PPO variance & LG collapse risk). Add `corr(z_t, next_turn_mean)` readout to catch GRU counter-steering. |
| **2. A3 (drop holding places) & F (cut `big_order`)** | **Keep A3; replace F** | Drop holding places now (and renormalize `slowplan` over the 9 kept targets). Do **not** cut `BIG_PICK_SEQ` (it's weapon pickup pay, not item cycling); instead **give `head2` combat pay (`pay4[:, 1]`)**. |
| **3. Control for checks** | **Yes (`3.0c` end, `2.2e` every 4th)** | `3.0c`'s end under its own saved settings is the exact ablation control. |
| **4. Run length** | **60–100 updates** | Long enough for new zero-init heads (B, C), `head2` combat pay, and the 25-update ramp to settle past update 40's falsification checks, without turning a POC/teacher-prep run into a marathon before the meld. |

---

## Summary Checklist of Edits to `CARD.md` / `DETAILS.md` Before Building

1. **Fix `head2` reward split (replace Section F):** Feed `pay4[:, 1]` (`fight`: damage, frags, deaths) into `head2`'s `b_hr` (`h2cpg_ = 1.0`, straight or 0→10 ramp), keep `BIG_PICK_SEQ` intact, and verify `h2_choice_warm` doesn't freeze `head2` at start.
2. **Cut C3 (4 counterfactual lookahead inputs):** Keep C1 (4) + C2 (3) + C4 (2) = 9 clean inputs.
3. **Smooth A2's contact switch:** Use `fade = clip(time_since_seen / CONTACT_S, 0, 1)` combined with the 0→25 ramp instead of a hard `2.0 s` step.
4. **Check `note_hunt` under A1:** Confirm seeing the enemy does not immediately end the `"the enemy"` trip (`intent_done = True`) and force a mid-fight target redraw; build all-pairs tables from full `RouteField` (with pads/teleporters/`JUMP_OPEN`), not `order_maps`' walk-only `walk_t`.
5. **Tighten B's build spec:** Draw `walk` alongside `body (27)` before computing played body; widen `KEY_SETS` masks to 27 bits with `0` entropy bonus on `body`; use smaller residual MLPs (64 Aim, 32–64 Fire) with Kaiming-init hidden layer + zero-init final layer; pass `deg/10` + `tanh(deg/5)` to Fire.
6. **Add two diagnostic readouts:** (a) `corr(z_t, mean(turn_dist_{t+1}))` in contact (detects GRU counter-steering the dice); (b) `head2` vs `fight.lever` vs `slowplan` logit contribution on `EN_INTENT` (verifies `head2` actually drives hunting).
7. **Renormalize `slowplan` under A3** over the 9 remaining targets, and align `MELD.md` §3.3 for pulling 3.0d's joint Body → Aim → Fire head in 3.1.
