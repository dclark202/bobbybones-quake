# Run 3.1 ("The Meld") — Critical Design & Code Review

Reviewed against `CLAUDE.md`, `STATE.md`, `DEVIATIONS.md`, `WORKLOG.csv` (`W-079` to `W-106`), `SPEC.md`, `settings/game.toml`, `settings/train30.toml`, `teacher/`, `game/`, and the built table modules (`game/spot_facts.py`, `game/item_rows.py`, `game/events.py`, `tests/tables/`).

Findings are ordered **most serious first**. Every claim cites the exact file and line numbers read from the repository. Section 2 summarizes the code audit of `game/spot_facts.py` and `tests/tables/` (plus the newly built `game/item_rows.py` and `game/events.py` they test). Section 3 gives a keep-or-change verdict on every `(proposed)` line across all eight design pages.

---

## 1. Ranked Findings (Most Serious First)

### F-01. `HEAD.md` invents "the teacher's 65 targets", contradicts `MELD.md` and the code, and traps the 40–55 unmapped item rows in a broken pull
- **Where it rests:**
  - `docs/design/HEAD.md:54-56, 75, 78-79`
  - `docs/design/MELD.md:69-81, 241, 277`
  - `docs/design/HANDS.md:32-33, 62-63, 69`
  - `SPEC.md:1382-1400, 2551`, `teacher/torch_policy.py:35` (`ACTION_DIMS[10] = 17`), `game/game_targets_route.py:159-162`
- **What is wrong:**
  1. **65 targets do not exist in the teacher.** `HEAD.md:54-55` says *"The teacher's 65 targets are matched to the rows by the pad they name"*, and `HEAD.md:78-79` specifies a test checking *"each of the teacher's 65 targets on each map names one row"*. In the code, the teacher's goal head (`ACTION_DIMS[10]`) has **17** outputs (`none`, `MH`, `RA`, `RL`, `RG`, `LG`, `YA`, `YA2`, `EN`, `H1..H8`), and `HOLD_TARGETS = false` (`SPEC.md:2551`) masks `H1..H8` to `-10000.0`. Only **9 teacher targets are live**, and where a map has two pads of the same weapon (such as two rocket launchers on Campgrounds or Hektik), the teacher's single `RL` target points dynamically only to whichever pad is nearest the player on that frame (`game/game_targets_route.py:159-162`, acknowledged in `MELD.md:77`).
  2. **Both pull rules fail silently on the 40–55 unmapped rows.** A map has 33 to 54 grouped item + drop rows (`game/item_rows.py:43, 108-129`, `tests/tables/test_item_rows.py:45-46`) plus `no destination` and `the enemy`. Only 8 or 9 of those rows match a live teacher target on any frame:
     - If `HEAD.md:53-55` is built as written (pulling the full share distribution without `MELD.md:69`'s conditional rescaling), every unmapped row — all 9–24 ammo boxes, SG/GL/PG/HMG pads, 25 and 50 healths, green armors, shard/bubble groups, 4 dropped weapons, and the farther duplicate weapon pad — is actively pulled toward `share = 0.0`.
     - If `MELD.md:69` and `MELD.md:79` are built as written (rescaling the student's shares across the 8–9 matched rows only, and turning **off** the Hands pull whenever the student's highest-share row has no teacher target — a rule `HEAD.md:56` and `HANDS.md:63` omit completely), the total share mass sitting on the ~42 unmapped rows is unconstrained by the Head pull. At update 0 with near-uniform scores across ~50 rows, an unmapped row has the highest share on **~82% of frames**, turning off the Hands movement/weapon/aim/fire pull and leaving `force_intent` with no teacher goal to shadow on four-fifths of the game.
  3. **Missing gradient stop during the staggered fade (`HEAD.md:55`, `HANDS.md:69`).** Head's share pull fades out *first*, while Hands' action pull — evaluated on the teacher shadowing `argmax(shares)` (`HEAD.md:56`) and student Hands reading `(shares, signal)` (`HANDS.md:19-20`) — stays live until the end of the fade. Neither page detaches `shares` and `signal` inside the Hands pull loss. Once Head's own pull fades, differentiating Hands' teacher-matching loss through `(shares, signal)` trains Head to pick whichever goal makes Hands easiest to imitate rather than whichever goal wins.
  4. **`log(shares)` creates `-inf` / `NaN` on masked rows and `-15` logit traps on unpicked rows (`HANDS.md:32`, `HEAD.md:75`).** `HEAD.md:75` requires masked-out rows (unused drop slots, dead enemy) to carry exact `share == 0.0`. Feeding `log(0.0) = -inf` into `scores = log(shares) + hands_scores` (`HANDS.md:32`) produces `NaN` gradients unless masked before `log`. Worse, the teacher's top target probability has a median of `0.990` and 90th percentile of `1.000` (`MELD.md:277`). Pulling student shares to `0.999` drives every other row's `log(share)` to `-7` to `-20`, digging a deep score well that prevents Hands' 40 Hz `hands_scores` from shifting attention onto a newly spotted enemy or opportunistic pickup during the 200 ms between Head ticks (`HANDS.md:33`).
- **Right fix:**
  1. Fix `HEAD.md:54-56, 78-79` to state the real 9 live teacher targets and reconcile explicitly with `MELD.md:69-81`.
  2. For duplicate weapon pads (2 RLs, etc.), map the teacher's weapon probability to the nearest pad (matching `game_targets_route.py:159-162`) and cap total unmapped-row mass softly early, **or** when an unmapped row is top, shadow the teacher on its nearest valid target (`none` or `EN` in contact) instead of dropping Hands' aim/fire/weapon supervision on 82% of early frames.
  3. Explicitly stop gradients (`.detach()`) on `shares` and `signal` inside the Hands teacher-pull loss (`HANDS.md:63-69`); only PPO pay gradients should flow from Hands back into Head (`HANDS.md:51`).
  4. Pass Head's **masked pre-softmax log-shares (`log_softmax` with `-1e9` mask, temperature/floor-clamped e.g. `>= -6.0` for live rows)** into `HANDS.md:32` instead of `log(shares)` on raw probabilities.

---

### F-02. Raw `NaN`s and `1e9` sentinels on live rows in `spot_facts.py`, `events.py`, and `item_rows.py` will poison network weights on step 1
- **Where it rests:**
  - `game/spot_facts.py:16, 464-475, 486-487, 545-562`
  - `docs/runs/3.1/measure/spot_facts_build.log:26-109, 1595-1617`
  - `game/events.py:16, 112, 154, 340, 351-352`
  - `game/item_rows.py:65, 515-518`
  - `docs/design/TABLES.md:169-170, 240-241`, `docs/design/BRAIN.md:34-40`
- **What is wrong:**
  1. **`spot_facts.py` outputs `NaN` on live standing points that players actually visit.** `spot_facts.py:16` encodes *"no way"* and *"none on this map"* as `NaN`. Because `RouteField` (`game/game_base3_route.py:58-81, 278-279`) marks any node reachable *from* a spawn as live, one-way drop ledges, isolated platforms, and maps lacking an item leave live points with `NaN` columns. In `spot_facts_build.log`:
     - **Lost World** has **1,178 / 1,178 live points (`100%`)** equal to `NaN` on Fact 20 (`way to railgun`, no railgun on the map), plus `11` live points with `NaN` on Facts 16–19, 21, 23 (`spot_facts_build.log:80-89`).
     - **Aerowalk** has **641 / 652 live points (`98.3%`)** equal to `NaN` on Fact 17 (`way to red armor`, unreachable in the walking/pro-jump graph) and `1` live point with `NaN` on Facts 12, 16, 18–21, 23 (`spot_facts_build.log:26-35`).
     - **9 of 10 maps** (every map except Campgrounds) have `1` to `12` live points with `NaN` in `cover` (Fact 12) and travel/spawn facts (`spot_facts_build.log:26-109`). `SpotFacts.zone` (`spot_facts.py:552-562`) likewise returns `NaN` for every zone on Lost World (Fact 20) and almost every zone on Aerowalk (Fact 17).
  2. **`events.py` outputs `NaN` inside every live (`mask == True`) event row.** `events.py:112, 154` initializes every row to `np.nan` and leaves inapplicable or unknown fields (`item`, `weapon`, `seen`, `open`, `end_x..z`, `lasted`, `dealt`, `taken`, `own_h..en_sd_a`, plus `rel` and `rel_end` in `events.py:351-352`) as `NaN` on active, unmasked rows (`tests/tables/test_events.py:166, 291`).
  3. **`item_rows.py` outputs `way_s = 1e9` (`WB.NO_WAY`) inside live (`mask == 1`) item rows.** When `way_ok == 0` (such as Aerowalk's Red Armor row from 641 of 652 standing points), `item_rows.py:515-518` leaves `way_s = 1e9` in the active row.
  4. In PyTorch, `0.0 * NaN` inside `nn.Linear` is `NaN` (even on masked rows before attention masking!), and `1e9` blows up activations by eight orders of magnitude. Neither `TABLES.md` nor `BRAIN.md` specifies finite fill values + validity flags at the input boundary.
- **Right fix:**
  - Declare one hard rule in `TABLES.md` (and enforce it in a single tensor-packing boundary tested by `CLAUDE.md` rule 8): **no tensor entering `nn.Module.forward` may ever contain `NaN`, `Inf`, or `1e9` sentinels, even in masked rows.**
  - For every optional/unreachable continuous column (`spot_facts` travel/cover, `item_rows.way_s`, `events` columns), pair a binary `valid / exists` flag with `0.0` (or finite cap, e.g. `30.0 s` scaled to `1.0` when `way_ok == 0`) in the continuous slot.

---

### F-03. Superhuman behind-wall item GPS and `0 ms` reaction leaks in `TABLES.md` and `game/item_rows.py` (violates `CLAUDE.md` Rules 9 & 12)
- **Where it rests:**
  - `docs/design/TABLES.md:87-89, 96, 187`
  - `game/item_rows.py:12-18, 252-255, 263-266, 291-305`
  - `game/events.py:94-100, 163, 180-183, 198-206, 275-285`
  - `game/game_step.py:240-243`, `DEVIATIONS.md:14` (row 7), `CLAUDE.md:46, 54` (Rules 9 & 12)
- **What is wrong:**
  1. **Silent pickups give exact enemy coordinates through walls.** In the simulator (`game/game_step.py:240-241`), **only** `MH`, `RA`, `YA`, `GA`, and weapon pads emit a pickup sound (`self._hear(0, ...)`). Health (`50`, `25`, `5`), armor shards (`5`), and all `9–24` ammo boxes play **no sound at all**, and `TABLES.md:187` states *"nothing tells him the enemy took an ammo box"*. Yet `game/item_rows.py:254-255, 291-305` (implementing `TABLES.md:96`, *"extending the belief the game keeps today ... to every row"*) watches the simulator's truth array `(self.prev | self.back) & ~up` for **every item on the map**. Whenever the enemy takes a silent ammo box, 25 HP, bubble, or shard within `1,200 u` (`_evt_reach`) and PVS (`_hear_ok`) behind a solid wall, `item_rows.py:303-304` flips **that exact pad's row** to `believed_taken = 1` and `age = 0.0`! That gives the player `< 36 u` behind-wall enemy GPS from silent items.
  2. **Identical sounds reveal exact pad identity.** Even for items that *do* make a sound (`YA`, `GA`, weapon pads), Quake Live plays one shared armor sound for `YA`/`GA` and one shared weapon-pickup sound for all weapons, with ~`60 u` positional uncertainty. `game/events.py:65, 204-205` respects this (`ITEM_ARMOR`, `ITEM_WEAPON` with `weapon = NaN`, at noisy `snd_pos`). `game/item_rows.py:303-304` contradicts `events.py` on the very same frame by marking the exact `RL` vs `PG` pad (or exact `YA1` vs `GA` pad) `believed_taken = 1`.
  3. **Zero reaction delay (`0.000 s`) on heard pickups and heard respawns.** `events.py:163` delays enemy perceptions by the human reaction buffer (`t_known = t + 0.100 s`, `tests/tables/test_events.py:178-180`). `item_rows.py:265-266, 303-304` updates `taken_at` and `know_at` on the **exact pickup/respawn frame (`0.000 s` delay)** (`tests/tables/test_item_rows.py:288, 387`).
  4. **Silent `50 health` leak in `events.py:203-205`.** Because `game_step.py:240` plays no sound for `50 health` (`_sound_kind` returns `None`, `events.py:98-100`), no sound is heard and no meeting opens (`events.py:285`), yet `events.py:205` still writes an `ENEMY_TOOK` row (`seen = 0`, `item = ITEM_H50`, `place = NaN`) behind walls via `note_take`!
  5. **Breaks server parity (`CLAUDE.md` Rule 9, `DEVIATIONS.md` row 7).** On a real Quake Live server, `minqlx` does not expose exact unseen pad pickups cleanly across all 61 entities (`DEVIATIONS.md` row 7 already flags route-only `_belief_update` as a server gap). Generalizing an unimplementable truth hook to all 61 items entrenches a simulator-only superhuman cheat.
- **Right fix:**
  - Make **one human-fair rule** (`CLAUDE.md` Rules 9 & 12):
    1. First, decide whether `50/25/5` health, shards, and ammo boxes emit pickup sounds in the simulator (`game_step.py:240`) as they do in real Quake Live (`misc/h_pickup`, `misc/ar1_pkup`, `misc/am_pkup`). Whatever emits a sound in QL should call `_hear` in `game_step.py`; nothing silent may trigger either `events.py` or `item_rows.py`.
    2. Never let an unseen enemy pickup index `item_up` truth by pad ID in `item_rows.py`! When a pickup sound is heard (after the `100 ms` human reaction delay), update pad belief **only** when a single pad matching that sound class sits unambiguously at the noisy `snd_pos` (or let the Brain infer which pad was taken from the `ENEMY_TOOK` event at `snd_pos`, while `item_rows` updates only on **own pickups**, **seen pads/seen takers**, and **heard respawn sounds** delayed by `100 ms`).

---

### F-04. Event reading "once per rollout" with invariant past embeddings is mathematically impossible with `ago` and ego-rotated `rel` inside the event row, and leaks closed-meeting futures
- **Where it rests:**
  - `docs/design/BRAIN.md:37-40, 94`
  - `docs/design/TABLES.md:151-152, 160, 169-170, 176-177, 295`
  - `game/events.py:42-43, 308-321, 328-352`
- **What is wrong:**
  1. **`ago` and ego-frame `rel` / `rel_end` change for *every* historical event at *every* tick.** `TABLES.md:169-170` and `game/events.py:343-352` compute `ago = now - t` and rotate every event's `(x, y, z)` and `(end_x, end_y, end_z)` into the player's **current** feet position and facing yaw (`rel`, `rel_end`). Therefore, an old event's input vector changes on every Brain tick (`5 Hz`).
  2. **Storing one event list per rollout (`TABLES.md:295`) and reading all events in "one pass per rollout" (`BRAIN.md:39-40`) breaks causality and rollout/learner parity.** Across a `384`-frame (`9.6 s`) rollout (`48` Brain ticks), the player moves up to `3,000+ u` and turns dozens of times. Evaluating tick `0` of the rollout using the rollout-end snapshot (`t_end`, `pos_end`, `yaw_end`) feeds **future positions, future facing angles, and `ago` shifted by `+9.6 s`** into early ticks — so the learner evaluates a completely different network input than the actor ran during play!
  3. **Open-to-closed meeting mutation leaks future fight outcomes into earlier ticks of the same rollout.** `events.py:312-321` mutates the meeting row **in place** when it closes (`open = 0`, `end_x..z`, `seen_any`, `lasted`, `dealt`, `taken`, `weapon`). If only the end-of-rollout `rows [256, 24]` buffer is saved (`TABLES.md:295`), then for every earlier tick in that rollout where the meeting was still open (`open == 1`), the learner reads the **future damage dealt/taken, future duration, and future exit position** of a fight that had not ended yet!
  4. **Direct contradiction between `TABLES.md:176-177` and `BRAIN.md:38-39, 94`.** `TABLES.md:176-177` says the reader is *"re-run over the whole stored list, so a correction reaches an old event as directly as a new one"*, whereas `BRAIN.md:38-39, 94` insists each event only looks back at earlier events so *"when a new event arrives, no old event's reading changes"*.
  5. **Two concrete bugs in `game/events.py`:**
     - **Blindness to enemy weapon during an open meeting (`events.py:298-309, 319-320`):** If a meeting opens by hearing a footstep (`seen = False`, so `r[weapon] = NaN` at line 299) and `0.05 s` later the enemy steps into view holding a Railgun (`self.m_w[i] = RG` at line 309), `r[weapon]` is **not written until the meeting closes** `3.0 s` after the fight ends (line 320)! Throughout the entire active fight, the meeting row says `weapon = NaN`.
     - **Zero reaction delay on meeting close (`events.py:163, 312-321`):** `t_known` is only set at meeting open; when a meeting closes or updates, the changed columns appear immediately with `0 ms` reaction delay.
- **Right fix:**
  1. **Split intrinsic event facts from current-observer relation (rotary/relative attention bias or query-side projection):** Embed each event's **map-fixed** intrinsic columns (`kind`, `item`, `weapon`, `score`, `own_h/a`, `en_h/a`, `dealt/taken`, `lasted`, plus map `(x, y, z)` or place embedding) causally once, and inject `(t_now - t_event)` and ego-relative `(rel_fwd, rel_left, rel_up)` at the **cross-attention step** when the Brain's 5 Hz state queries the event table! Then past closed-event keys/values genuinely stay invariant across all 48 ticks of a rollout (`BRAIN.md:38-39`).
  2. **Never overwrite an open meeting in-place for learner replay** (either append a `MEETING_END` row or snapshot the single active `m_row`'s open state per Brain tick — only 1 row × 48 ticks = 48 small structs per rollout — so tick `k` never sees tick `k+20`'s closed damage/duration).
  3. Update `events.py:308-309` (respecting `_delay_s`) so first sight of the enemy's weapon is visible while the meeting is open (or read via current flat enemy-weapon sight).

---

### F-05. `CRITIC.md` silently loses `"drops"` pay, pulls toward teacher value heads that do not exist, leaves horizons and GAE lookahead undefined, and injects unthrottled 87-second variance into 40 Hz motor actions
- **Where it rests:**
  - `docs/design/CRITIC.md:39-57`
  - `game/game_weapons.py:65-75`, `game/game_pay.py:315-317`, `game/game_pay_combat.py:61-75`
  - `teacher/fight22.py:37-50`, `teacher/train/ppo_prep30.py:101-120`, `teacher/train/aux_fight30.py:41-50`, `settings/train30.toml:55-62, 148-159`
- **What is wrong:**
  1. **Live `"drops"` pay is silently lost (`CLAUDE.md` Rules 2 & 7).** Picking up a dropped RL, LG, or RG pays `BIG_PICK_SEQ = (0.10, 0.06, 0.05)` zero-sum (`game/game_weapons.py:65-75`), booked to `"drops"` (`game/game_pay.py:315-317`). In `teacher/fight22.py:38-50`, `"drops"` is placed in **`other` (`pay4[:, 3]`)** — it is **not** in `ITEMS`, `FIGHT`, or `WIN`! `CRITIC.md:39-45` defines only three live parts (`Items and stack`, `Fight`, `The judge`, plus weight-0 `The result`). Any pay mapped by `fight22`'s 3 buckets silently deletes `"drops"` pay! (`"rail"` — `RAIL_FAR_PAY = 0.2` in `game_pay_combat.py:61-75` — is also split inconsistently in `teacher/`: `fight22.py:39` puts `"rail"` in `ITEMS` at 87 s, whereas `ppo_prep30.py:108-111` excludes `"rail"` from `r_long` and leaves it in `0.999`!)
  2. **The teacher value heads `CRITIC.md:40-43, 54` claims to pull toward do not exist at those horizons.**
     - `CRITIC.md:42, 54` pulls the `Fight` critic (`gamma = 0.999`, `17 s` half-life) toward *"the teacher's value of the same pay and horizon"*. In `teacher/`, **`pol.v` (`ppo_prep30.py:101`) predicts the sum of *all* reward (`items + fight + win + drops`) at `0.999`**, while **`LeverNet` `Vb_[:, 0]` (`aux_fight30.py:41-45`) predicts 8-frame tick sums of `fight` at `gamma = 0.9998^8` (`87 s` half-life)**! There is **no** `0.999` fight-only teacher critic.
     - `CRITIC.md:43` gives `The judge` horizon `"The teacher's"` without naming a number. In `teacher/`, `pol.v` discounts `win_part` at `0.999` (`17.3 s` half-life), while `head2.v` (`train30.toml:60`) and `LeverNet` `Vb_[:, 1]` (`aux_fight30.py:41`) discount `WIN` at `0.9998` (`86.6 s` half-life) — a **5× horizon difference**, and neither `pol.v` nor `head2.v` is a frame-level judge-only value head!
     - Even `pol.v2[..., 1]` (`r_long` at `0.9998`, `ppo_prep30.py:108-114`) includes `"drops"` and excludes `"rail"`.
  3. **Distributional bands vs. scalar teacher pull is ill-posed (`CRITIC.md:49, 54`).** Pulling a multi-band categorical distribution (`CRITIC.md:49`) toward a single scalar teacher mean (`CRITIC.md:54`) has no unique target distribution; projecting the teacher's scalar expectation to a narrow two-hot spike forces the student critic to collapse the very multi-modal spread ("win big or lose big") that `CRITIC.md:49` wants!
  4. **Missing GAE lookahead (`lambda`) and long-horizon motor variance throttle (`CRITIC.md:46-47`).** In `3.0d`, motor PPO uses `lam = 0.98` (`1.25 s` GAE lookahead) and **dynamically throttles** the `0.9998` item advantage so its RMS never exceeds `long_cap = 0.5` of the `0.999` advantage (`ppo_prep30.py:115-118`, `train30.toml:149`), while 5 Hz `head2` uses `lam = 0.998` (`12.5 s` lookahead, `train30.toml:61`). `CRITIC.md:46-47` sums raw advantages across `87 s` and `17 s` heads with no `lambda` specified and no variance throttle: `lam = 0.98` makes Head nearly myopic beyond `1.5 s`, while `lam = 0.998` without throttling floods 25 ms mouse-aim updates with 87-second item-cycle noise.
- **Right fix:**
  1. Explicitly assign **every** live pay part in `SPEC.md` (`game_pay.py` book) to one of the three critic heads: put `"drops"` in `Items and stack`, put `"rail"` in `Fight` (it is a combat hit reward, not a map pickup!), and assert in tests (`CLAUDE.md` rule 8) that `part_items + part_fight + part_judge == total_reward` to `1e-7` on every frame.
  2. **Drop the teacher-critic pull (`CRITIC.md:54`) completely.** The critic sees full simulator truth from frame 1 (`CRITIC.md:13-22`) while the student's policy is already held steady by the Head/Hands action pull during early updates; `10–20` updates of on-policy rollouts warm up a truth-reading critic cleanly on the student's *actual* pay split without forcing fake matches to non-existent teacher heads.
  3. Set explicit horizons and GAE `lambda`s per role: `gamma = 0.9998, lam = 0.995` (`5 s` GAE) for `Items and stack` and `The judge`; `gamma = 0.999, lam = 0.98` (`1.25 s` GAE) for `Fight`; and either down-weight `87 s` advantages on 40 Hz aim/fire or keep `long_cap` RMS normalization when combining part advantages for Hands vs. Head.

---

### F-06. Item timers leak directly into `Hands`, violating `W-083` and failing `HANDS.md`'s own bit-exact test
- **Where it rests:**
  - `docs/design/TABLES.md:83, 91, 92`
  - `docs/design/HANDS.md:17, 24, 32, 80-81`
  - `game/item_rows.py:58-59, 79-80, 420-439, 468-470`
  - `WORKLOG.csv:84` (`W-083`)
- **What is wrong:**
  1. `W-083` and `HANDS.md:24` strip all item clocks and respawn timers from `Hands` so `Head` alone times items, and `HANDS.md:80-81` mandates a test where *"changing the item timers ... with the head's shares and signal held, leaves the hands' outputs identical to the bit."*
  2. Yet `TABLES.md:83, 91, 92` marks three timer-derived columns as **`Read by: All`** (and `HANDS.md:17` explicitly gives `Hands` *"what it would add to him now"*):
     - **`members_up` (`TABLES.md:91`, `item_rows.py:420-421`):** equals `1` when `since_taken >= respawn` and `0` while on timer — a 1-bit timer clock on every single item row!
     - **`worth` (`TABLES.md:83`, `item_rows.py:433-434`):** `TABLES.md:83` defines `worth` as `0` when he *"believes it gone"* (in `item_rows.py:433-434`, group `worth` multiplies by `n_up`, while single-item `worth` does *not* — so `item_rows.py` also contradicts `TABLES.md:83` on single items!). Whenever `worth` depends on `n_up` / belief, changing an unseen item's timer changes `worth` and breaks `HANDS.md:80-81`!
     - **`drop_left` (`TABLES.md:92`, `item_rows.py:468`):** counts down the believed seconds left on a dropped weapon (`30 s -> 0 s`).
  3. Because `HANDS.md:32` computes `scores = log(shares) + hands_scores` with unbounded `hands_scores`, giving `Hands` `members_up` (or belief-gated `worth`) lets `Hands` see which items across the map just came off timer and override `Head` at 40 Hz, turning `Head` back into a passenger.
- **Right fix:**
  - Mark `members_up`, `drop_left`, and `drop_time_known` as **`Read by: Head, brain`** (never `Hands`).
  - Define **`worth`** purely from **own current stack/ammo vs. the item's full grant** (`min(cap - own, full_amount)`, ignoring timer belief for both single items and groups — fix `item_rows.py:433` to use `len(ids)` instead of `n_up`, or give `Brain`/`Head` `believed_worth = worth * (members_up / len(ids))` separately). `Hands` still gets `seen_up` and `seen_gone` (`TABLES.md:85`) for pads physically in front of its eyes, and `HANDS.md:80-81` passes to the bit.

---

### F-07. Brain lessons in `BRAIN.md:72, 74` violate `CLAUDE.md` Rule 11 (teaching perception bias instead of truth) and exceed the `9.6 s` rollout horizon
- **Where it rests:**
  - `docs/design/BRAIN.md:72, 74`
  - `CLAUDE.md:51` (Rule 11: *"The brain knows the game state and is trained only on the simulator's truth"*)
  - `docs/design/TABLES.md:151, 160, 163, 277`, `teacher/control.py:8-13`, `settings/train30.toml:160` (`steps = 384`, `9.6 s`)
- **What is wrong:**
  1. **Training on *"the seat's own list a little later"* (`BRAIN.md:74`) violates Rule 11 and teaches deafness.** `BRAIN.md:74` scores the Brain's next-enemy-pickup and next-meeting forecasts against *"the seat's own list a little later, at no simulator cost."* An uncontested cross-map Mega or Red Armor taken by the enemy out of earshot **never enters the seat's event list** (`TABLES.md:151`, `events.py:200-206`). Scored against its own future event list, the Brain is actively punished for predicting silent cross-map enemy pickups — the exact hidden-state inference a duel brain exists to make! It also learns its own LG-muffling (`LG_DEAF`, `game_base2_pay.py:106-109`, shrinking earshot from `1,200 u` to `420 u`) as "the enemy stopped taking items."
  2. **`15–90 s` labels do not exist inside a `9.6 s` rollout (`BRAIN.md:72, 74`).** Rollouts are `384` frames (`9.6 s`, `settings/train30.toml:160`). Yet `BRAIN.md:72` asks *"Who takes [each item] next, and in how many seconds"* (`25–35 s` respawns; `CONTROL_H = 90.0 s` in `TABLES.md:277`), and meetings / perceived enemy pickups occur every `15–16 s` on average (`TABLES.md:160, 163`).
  3. **How the teacher avoided this — and why `BRAIN.md` misses it:** In `teacher/control.py:8-13`, the 90-second item-race head stored **detached `float16` hidden states** in a ring buffer until pickups resolved up to `90 s` later, training **only a standalone linear readout with zero gradient flowing into the Brain's weights**! Backpropagating through the Brain's GRU and table/event readers cannot wait `90 s` across 9 PPO updates without stale weights, while truncating inside `9.6 s` leaves `60–75%` of item cycles unresolved.
- **Right fix:**
  1. Train **every** Brain lesson strictly against **simulator ground truth** (`CLAUDE.md` Rule 11): true next enemy pickup of big items/weapons (`MH, RA, YA, GA, wp`) and true next enemy contact/damage/sight — recorded cleanly in a small truth ring buffer at negligible cost (`2` floats per pickup).
  2. Handle the `9.6 s` rollout boundary cleanly with **right-censored time bands**: use bands inside the rollout (`<1 s`, `1–2.5 s`, `2.5–5 s`, `5–8.5 s`, and `>8.5 s / not before rollout end`). For any tick within `8.5 s` of the rollout's end where no event occurred yet, score the exact survival likelihood `P(T > t_remaining)` (`log sum` over bands beyond `t_remaining`). Every tick in the rollout then gives an exact, unbiased truth gradient into the Brain's GRU and readers with zero multi-rollout delay! (If full 35-second "who takes next" supervision is also wanted during offline Brain pre-training on complete 10-minute games, full uncensored labels are trivially available there.)

---

### F-08. Coordinate-frame smearing between 5 Hz `Brain` and 40 Hz `Hands`, and clipping of negative spike inputs in 8-frame `mean`/`max` pooling
- **Where it rests:**
  - `docs/design/BRAIN.md:20, 50`, `docs/design/STUDENT.md:25`, `docs/design/HANDS.md:21`
  - `teacher/btoken.py:3-7, 151-160`, `teacher/belief.py:52-54, 77-82`
  - `SPEC.md:1611, 1861-1862`
- **What is wrong:**
  1. **Stale ego-vectors rotate with the player's crosshair for 175 ms (`BRAIN.md:50`, `HANDS.md:21`).** `BRAIN.md:50` outputs the enemy summary (`where he is`, etc.) *"in `forward, left, up` from the player"*, and `HANDS.md:21` holds that vector fixed across the 7 intervening motor frames (*"Brain's tick, held between"*). At `MAX_YAW_SPEED = 1,200 deg/s` (`30 deg/frame`, `SPEC.md:1611`), a player turns up to `210°` between two Brain ticks. Holding `(forward, left)` constant while turning `180°` swings the believed enemy position `180°` to the wrong side of the room! In the teacher, `teacher/btoken.py:3-7, 151-160` explicitly stored Brain position/direction predictions in **map coordinates** and re-rotated them into the player's current yaw and feet position on every 40 Hz frame. `BRAIN.md` and `HANDS.md` silently dropped this (`CLAUDE.md` Rule 2).
  2. **Raw 8-frame `max` clips negative directional spikes to `0.0`, and raw `mean` smears ego-vectors across 8 yaws (`BRAIN.md:20`, `STUDENT.md:25`).** `BRAIN.md:20` takes raw *"mean and max over the 8 frames since its last tick"* of the ~300 flat inputs. In the teacher, `teacher/belief.py:52-54, 77-82` ran `h = tanh(Linear(x_t))` **on each of the 8 frames first**, and only then took `(h.mean, h.max)` over learned positive/negative features! Taking elementwise `max` directly on raw signed one-frame spikes — such as `hits: hit came from (sin)` and `(cos)` (`SPEC.md:1861-1862`), which equal `-1.0` for a rail shot from the right or behind on 1 frame and `0.0` on the other 7 frames — yields `max(-1.0, 0, ..., 0) = 0.0`, erasing the `max` channel for all negative directions! Meanwhile, averaging ego-rotated vectors across 8 frames while spinning averages canceling sines and cosines toward zero.
- **Right fix:**
  1. Output the Brain's spatial enemy summary (mean/mode positions and movement direction) in **map coordinates** at 5 Hz, and transform them into `(forward, left, up)` from the player's **current** `(pos, yaw)` at 40 Hz before `Hands` reads the enemy row (matching `btoken.py:151-160`).
  2. Run one small shared linear+SiLU layer (`~300 -> 128`) **per frame** over the 8 flat-input frames (after rotating any per-frame ego vectors to tick-8's yaw, or letting the 40 Hz projection extract both `+x` and `-x` features before `[mean, max]` pooling, matching `belief.py:77-82`). Cost for 8 frames × 128 wide is negligible (`~0.3M` MACs per Brain tick).

---

### F-09. Dead body combinations (`WALK_NO_JUMP`), contradictory body pull rules, missing weapon/fire lock equivalence, and false teacher aim/fire conditioning in `HANDS.md`
- **Where it rests:**
  - `docs/design/HANDS.md:42-50, 64-66, 75`
  - `docs/design/MELD.md:296-299`
  - `game/game_base2_keys.py:227, 239-246`, `game/game_keys.py:84-118, 155-158, 201`, `game/keys_will_play.py:55-68`
  - `teacher/train/move_aim.py:13-22, 60-67`
- **What is wrong:**
  1. **9 of the 54 body outputs are permanently dead (`CLAUDE.md` Rule 7).** `HANDS.md:42, 75` defines `3 × 3 × 3 × 2 = 54` body combinations and requires a test that *"each teacher action maps to one body"*. In `game/game_base2_keys.py:227, 239-246` (`WALK_NO_JUMP = True`, called unconditionally in `game_keys.py:201` and `keys_will_play.py:61`), **every `(jump, walk=1)` combination is rewritten to `(none, walk=1)` before finger locks run**. The 9 `(fwd, str, jump, walk=1)` actions can never execute `jump + walk` on any frame. Keeping 9 permanently redundant outputs violates `CLAUDE.md` Rule 7 and complicates entropy/pull scoring; the real joint action space has **`3 × 3 × 5 = 45` live body combinations** (`(none/crouch, walk=0/1)` + `(jump, walk=0)`).
  2. **Equivalence summing is needed on *every* frame and on `weapon key` and `fire`, not only *"When a lock overrides part of the rolled body"* (`HANDS.md:49-50`).**
     - Even when all movement fingers are unlocked (`hold >= 3`), reversing `forward <-> back` or `left <-> right` forces one frame of `none` (`game_keys.py:102`), so rolling `back` while moving `forward` plays the exact same frame as rolling `none`! Moreover, `crouch` and `walk` share the `LITTLE` finger budget (`game_keys.py:105-111`): on any frame where `crouch` changes, `walk` is locked out (`little_free` becomes `False`). Thus equivalence classes must be computed unconditionally on every frame by running `keys_will_play` across all 45 bodies (`[N, 45]` boolean mask of which candidates produce the same played keys).
     - `game_keys.py:84-94, 114-118, 155-158` (`KS_HEADS = (0, 1, 2, 5, 6, 7)`) **also** locks `fire` for 4 frames (`FIRE_HOLD = 4`, so `fire=0` and `fire=1` play identically while locked) and locks `weapon key` for 4 frames (`wkey_hold < 4`), **plus** rolling `wkey = 0 (none)` and rolling `wkey = currently_held_weapon` produce the exact same played state! `HANDS.md:49-50` omits equivalence summing on `weapon key` and `fire`, re-introducing the exact dead-choice PPO ratio noise that `KS_HEADS` fixed in `3.0d`.
  3. **`HANDS.md:64` contradicts `MELD.md:296-297`.** `HANDS.md:64` multiplies the teacher's four movement distributions into 54 odds, whereas `MELD.md:296-297` sums `walk` out of the student's body distribution to 27 odds and pulls `walk` separately. (Multiplying the teacher's 4 heads and folding `(jump, walk=1)` mass into `(none, walk=1)` over the **45** live bodies — or scoring over the frame's `keys_will_play` equivalence classes — is strictly cleaner and preserves joint walk coupling.)
  4. **Rolled vs. played `weapon key` in the chain (`HANDS.md:44-45`) and false teacher conditioning claim (`HANDS.md:65`).**
     - `HANDS.md:44-45` feeds *"the body that will play and **the weapon key**"* into `turn/pitch` and `fire`. When `wkey_hold < 4` blocks a rolled switch, aim and fire must read **the weapon that will actually be in hand after the lock**, not the blocked key roll!
     - `HANDS.md:65` claims *"The teacher's aim and fire odds are worked out for the body **and weapon** the student played."* In `teacher/train/move_aim.py:13-22, 60-67`, `MoveAimNet.aim_add(z, p11)` reads **only `p11` (the 11 body numbers: 9 one-hot `fwd/str/ crouch-jump` + `walk` + `ground`) and does NOT read any weapon key**, while `MoveAimNet.fire_add(z, p11, turn_deg, pitch_deg)` reads `(p11, student_turn_deg, student_pitch_deg)` — requiring the student's **drawn turn and pitch angles**, which `MELD.md:298` notes and `HANDS.md:65` omits!
- **Right fix:**
  1. Size `body` to **45** live combinations (`WALK_NO_JUMP` respected by construction).
  2. Score PPO `logp`, entropy, and teacher KL on **the played equivalence class** (`logsumexp` over all choices yielding the same played state via `keys_will_play`) for **all three discrete gated heads**: `body (45)`, `weapon (10)`, and `fire (2)`.
  3. Feed **played body + effective weapon in hand** into student `turn/pitch` and `fire`, and evaluate `teacher.move_aim` using `(student_played11)` for aim and `(student_played11, student_turn_deg, student_pitch_deg)` for fire (`move_aim.py:60-67`).

---

### F-10. Bugs in `game/spot_facts.py` and tautological tests in `tests/tables/test_spot_facts.py`
- **Where it rests:**
  - `game/spot_facts.py:18, 109-110, 164-177, 199-212, 424-426, 552-562`
  - `tests/tables/test_spot_facts.py:128-132, 300-345`, `WORKLOG.csv:101` (`W-100` / `B-16`)
  - `game/game_setup_arena.py:209-217`, `game/game_inputs.py:72`, `game/game_pay_combat.py:63-66`, `SPEC.md:63`
- **What is wrong:**
  1. **`SpotFacts.zone` inverts `"hazard"` (`Fact 22`) so a zone's `"best"` hides lava and void drops (`spot_facts.py:109-110, 558`).** `TABLES.md:241` defines each place's aggregated facts as *"mean and best across its points"*. `spot_facts.py:109-110` puts travel times (`12, 16..21, 23`) in `BEST_MIN` (taking `nanmin`) and takes `nanmax` for everything else — **including Fact 22 (`hazard`, distance to nearest lava, slime, or lethal drop)**. Taking `max(distance to hazard)` across a room reports only the corner farthest from the lava pit (`512 u`), hiding the fact that the room contains lava! (`Fact 24`, `"seen from"`, also takes `max`, reporting the single most exposed square inch of a room as its "best".)
  2. **`test_spot_facts.py:129` tests `SpotFacts.zone` against `SF.BEST_MIN` itself (violates `CLAUDE.md` Rule 8).** Instead of testing what `"best"` means for each named fact independently, `test_spot_facts.py:129` branches on `c in SF.BEST_MIN`, rubber-stamping whatever `BEST_MIN` omits.
  3. **Item sight (`Facts 9–11`) and player sight (`visibility`) disagree with the game's actual sight rules (`spot_facts.py:18, 164-177, 424-426`).**
     - `spot_facts.py:424-426` traces from standing eye (`+26 u`) directly to `world.item_pos[k]` (which `game_setup_arena.py:209-217` settles with a `(-15,-15,-15)` box, sitting `15 u` off the floor) requiring `frac >= 1.0 - 1e-4`. In the actual game, item sight (`game_inputs.py:72`, `item_rows.py:325`) caps at `BELIEF_SEE = 1,500 u` and stops **`24 u` short** of `item_pos` (or lifts `+16 u` in `game_pay_items.py:211`), so pedestals, steps, and lips block `spot_facts` rays that the player clearly sees in play!
     - `spot_facts.py:18, 164-177` traces player-to-player visibility out to `SIGHT_FAR = 8,192 u` to `origin + 4 u`, whereas actual game sight (`SPEC.md:63`, `game_pay_combat.py:63-66`) caps at **`SIGHT_DIST = 4,000 u`** to `origin + 8 u`.
  4. **`fall_drop = 256.0` ignores water and jump-pad cushions (`spot_facts.py:199-212` vs `W-100` / `B-16`).** `W-100` decided `B-16` (water/cushion surfaces are safe landings, not fall hazards) is fixed for 3.1. `spot_facts.py:207-211` checks only `trace_box` drop distance `> 256 u` and `DEADLY` (`lava | slime`), flagging safe high drops into water (such as Cure's pool) as hazards (`Fact 22`) and cutting off safe escape drops (`Fact 15`). Once `B-16` lands, `spot_facts` v3 caches on disk must be rebuilt after checking water contents at landing.

---

### F-11. Teacher inputs and Brain lessons lost without being disclosed (`CLAUDE.md` Rules 2 & 3)
- **Where it rests:**
  - `docs/design/TABLES.md:45, 132, 138`, `docs/design/MELD.md:247-248`
  - `docs/design/BRAIN.md:25, 61-76`
  - `SPEC.md:105-176, 1637, 2069`, `game/inputs_groups.py:194, 254`, `teacher/track_z.py:9-12`, `teacher/ahead.py:10`, `teacher/tracker.py:14-15`, `game/game_truth.py:208, 392`
- **What is wrong:**
  1. **Weapon table (`TABLES.md:132`) loses floor-below-lead, conflates seen lead with believed enemy, and leaves unseen aim error ambiguous:**
     - `_in_lead` (`game/inputs_groups.py:254`, `SPEC.md:2069`) currently computes **both** distance to the splash surface along the shot line **and** *"the floor under the meeting point lies below it by"* (whether a predicted rocket/grenade intercept is in mid-air vs. right over splashable floor — critical for rocket vs. LG choice). `TABLES.md:132` keeps only the first (`"surface behind the lead point"`) and silently drops floor-below-lead!
     - `inputs_groups.py:194` computes lead **only while the enemy is currently seen (`seen_now`)**; `TABLES.md:132` says *"where he sees or believes the enemy"* (computing ballistic intercept off a stale unmoving point without velocity produces garbage lead angles).
     - Setting hitscan aim error (`TABLES.md:132`) to `0` when unseen `> 5 s` makes *"no enemy"* identical to *"crosshair dead on the enemy's chest (`0 deg` error)"* unless paired with an explicit `aim_valid` column.
  2. **Rocket 24 extra inputs (`TABLES.md:138` vs `MELD.md:247-248`) stripped from `Brain`:** `MELD.md:247-248` (Decided 12-09 #2) puts rocket burst and floor-at-feet point **on the rocket's weapon row**, whereas `TABLES.md:138` keeps those 24 numbers flat for **`Hands` only**. Today the teacher's Brain reads cols `0..683`, which **includes** the rocket floor/splash geometry (`cols 663–682`, `SPEC.md:1637`). Keeping them flat for Hands only contradicts `MELD.md:247-248` and hides rocket-splash geometry from the Brain's fight outcome forecast.
  3. **Projectile table (`TABLES.md:45`, `BRAIN.md:25`) loses ownership and uses ill-defined 8-frame pooling:** Today `SPEC.md:105-176` uses 8 fixed positional slots (`6 enemy + 2 own`). Turning them into unordered rows (`TABLES.md:45`) erases **whose rocket/grenade it is (`enemy` vs `own`)** unless an explicit ownership flag column is declared! And `BRAIN.md:25` (*"Up to 8 rows (the nearest in the 8 frames)"*) is undefined when 16 projectile observations across 8 frames have rotating ego-coordinates and no projectile-ID tracking across frames (just pass tick-8's current projectiles up to 8 rows + a flat 8-frame summary of closest incoming enemy projectile).
  4. **Four live teacher Brain lessons dropped in `BRAIN.md:61-76` without disclosure:**
     - **Enemy 2D movement direction (`dir` in `teacher/track_z.py:9-12`):** Live at weight `0.25` in `train30.toml:114` and sent to Hands via `btoken.py:20`. `BRAIN.md:68` keeps enemy speed and ground state, dropping movement direction.
     - **Time until enemy next enters sight (`appear` `<1, 1-3, 3-6, >6 s` in `ahead.py:10`; `con2, con5` in `tracker.py:15`):** *Not* covered by *"next meeting"* (`BRAIN.md:74`), because meetings stay open across `3.0 s` gaps (`MEET_GAP`), so peeking round a pillar mid-meeting writes no new meeting!
     - **Off-contact fight/death risk (`idie5/10, hedie5/10` in `tracker.py:14` vs `game_truth.py:392`):** `_fight_step` in `game_truth.py:392` labels damage/death **only on frames within `FIGHT_PRE = 1.0 s` of damage**. If `BRAIN.md:70` (*"If a fight happens soon"*) reuses `_fight_step`'s mask, the Brain receives **zero supervision on >80% of frames** (approaching a stacked enemy `2–5 s` before shots land), so Head reads an uncalibrated forecast when deciding whether to commit or leave (`CLAUDE.md` Rule 16).
     - **Missing `hmg` and `mg` in enemy weapon truth (`TRACK_OWN` in `game_truth.py:208`):** `BRAIN.md:67` says *"Which weapons he holds"*, whereas existing `TRACK_OWN` omits `HMG` (present on Battleforged, Cure, Sinister) and `MG`.

---

### F-12. Stale cross-page contradictions that will trip worker briefs
- **Where it rests:** Exact lines listed per row below.

| Topic | Page A (Stale / Conflicting) | Page B (Decided / Current) | Fix |
|---|---|---|---|
| **Event list length & float count** | `MELD.md:260` (`last 64 events`), `TABLES.md:293` (`64 x 25 = 1.6 KB`), `TABLES.md:326` (`events about 1,600`) | `STUDENT.md:64`, `TABLES.md:43, 152`, `BRAIN.md:26`, `STRATEGY_PLAN.md:19`, `game/events.py:55` (`256` events = `6,400` floats) | Update `MELD.md:260` and `TABLES.md:293, 326` to `256` rows (`~25 KB` per seat). |
| **Places / map zones** | `TABLES.md:191-193, 314` & `MELD.md:260` (*"the existing 16 to 24 zones"*, `sim/zones/<map>.json`) | `STUDENT.md:122`, `BRAIN.md:24` (`16 to 32 a map`), `WORKLOG.csv:101` (`W-100`: places redrawn from spot facts) | Update `TABLES.md` section 7a and `MELD.md:260` to match `W-100`. |
| **Item row count per map** | `TABLES.md:40, 74` (`20 to about 50 a map`) vs `BRAIN.md:21` (`31 to 61 a map`, raw ungrouped entity count) | `game/item_rows.py:43, 108-129` (`29 to 50` grouped map rows + `4` drops = **`33 to 54` rows**) | State `29 to 50 map rows + up to 4 dropped weapons (33 to 54 total, padded to 64)` everywhere. |
| **Movement pull while enemy in view** | `MELD.md:300-301` Open #4 (*"proposed: pulled, in and out of sight"*) | `MELD.md:253` Decided 12-09 #4, `HANDS.md:66`, `W-083` (*"no pull on movement while enemy is in view"*) | Delete stale Open #4 at `MELD.md:300-301`. |
| **Head recurrence inputs** | `STRATEGY_PLAN.md:90, 126` (*"reads ... its own last goal and its age from 3.1 on"*) | `HEAD.md:10, 20` (*"reads ... its own last shares and last signal"*) | Update `STRATEGY_PLAN.md:90, 126` (soft shares at 5 Hz have no discrete drawn goal or hold age). |
| **Frag / death `where` column** | `TABLES.md:161, 169` (*"each row carries ... where it was"*, without saying whose position) | `game/events.py:224-233` (writes `killer`'s own position on `FRAG` and `victim`'s on `DEATH`) | Document in `TABLES.md:161`: unseen kills must use killer's position (or `NaN`) so lava/splash deaths out of sight don't leak enemy location, **but** when the killer *sees* the victim die (`_sees(killer, v)`), recording the victim's death spot tells the Brain where the enemy's dropped weapon landed! |

---

### F-13. Dead flat inputs kept at zero violate `CLAUDE.md` Rule 7
- **Where it rests:**
  - `docs/design/HANDS.md:102-103`, `docs/design/TABLES.md:260-264`
  - `SPEC.md:1372-1375, 1637, 1904, 1906, 2153, 2589`, `CLAUDE.md:43` (Rule 7: *"Nothing switched off is kept. A part at zero is deleted."*)
- **What is wrong:**
  - With `zoom` omitted (`HANDS.md:102`), flat inputs `own hands: zoomed in` (`col 263`, always `0`) and `own hands: zoom finger free` (`col 265`, always `1`) (`SPEC.md:1904, 1906`) are dead constants.
  - Furthermore, the flat vector currently carries a duplicate column (`col 512` duplicates `col 234`, `SPEC.md:2153`) and 4 trailing enemy-way columns that neither network in `3.0d` reads (`cols 903–906`, `SPEC.md:1637`).
- **Right fix:**
  - Strip dead zoom columns (`263, 265`), duplicate `col 512`, and every retired flat block (`TABLES.md:269-279`) cleanly when declaring the student's ~250–300 flat vector (`CLAUDE.md` Rule 7), while keeping the frozen teacher's `907`-column `observe()` adapter isolated to `teacher/` (`CLAUDE.md` Rule 4).

---

### F-14. Offline Brain pre-training coverage gap, metric-gate wording (`CLAUDE.md` Rule 18), and a saturated `3.0c` second yardstick (`MELD.md:142`)
- **Where it rests:**
  - `docs/design/BRAIN.md:83-86`, `docs/design/STUDENT.md:108`
  - `docs/design/MELD.md:142, 174, 189, 218`, `WORKLOG.csv:78` (`W-077`), `STATE.md:10`, `CLAUDE.md:70, 76` (Rules 18 & 21)
- **What is wrong:**
  1. **Teacher-only pre-training distribution mismatch (`BRAIN.md:83-85`).** Pre-training the Brain strictly on `3.0d` vs `3.0d` games teaches the Brain what `3.0d` trajectories look like. At Update 0 of the meld, the fresh student misses jumps, stalls in odd corners, and takes fights `3.0d` avoids — visiting states outside the pre-training distribution right when `Head` and `Hands` rely on the Brain's outputs.
  2. **Rule 18 clarity (`STUDENT.md:108`, `BRAIN.md:85-86`).** `CLAUDE.md` Rule 18 states *"Stages open on the clock and never hold or step back on their own."* Because `BRAIN.md:85-86` says *"when its errors ... are no worse than the teacher's brain's ... he opens the run"*, state explicitly that Brain pre-training is a **separate offline job inspected and approved by the owner before Update 0 starts**, never an automated hold gate inside the training loop.
  3. **Stale `3.0c` mid-run yardstick (`MELD.md:142, 189`).** `MELD.md:142` still proposes a mid-run save of **`3.0c`** as the second check opponent, left over from before `3.0d` became the teacher (`MELD.md:218`). `3.0d`'s end already beats `3.0c`'s *final* save **`171–29` (`85.5%`)** (`W-077`) and `3.0c` played under a different game/hand setup (`HOLD_TARGETS = true`, `AIM_DICE_MEMORY_MS = 0`, `ENEMY_WAY = false`). Against a *mid-run* save of `3.0c`, the teacher and melded student will sit above `90–95%`, blinding the yardstick to late-run improvements (`MELD.md:174`).
- **Right fix:**
  1. Mix **20–30% perturbed-policy / pro-start / temperature-inflated games** into the offline Brain pre-training dataset so the Brain sees off-route and messy states before Update 0.
  2. Replace *"a save from the middle of 3.0c's run"* (`MELD.md:142, 189`) with **a mid-run save of `3.0d`** (such as `3.0d` update 40, which trained under `3.0d`'s exact game settings, went `128–72` vs `3.0c`, and still has plenty of headroom up to `3.0d` end's `172–28`, `STATE.md:10`).

---

## 2. Code Review of Built Modules (`game/spot_facts.py`, `tests/tables/`, and the Modules They Test)

| File & Lines | Severity | Finding & Required Fix |
|---|---|---|
| `game/spot_facts.py:16, 464-475, 486-487, 552-562` | **Critical** | Emits raw `NaN` on live standing points across 9 of 10 maps (`100%` of Lost World Fact 20; `98.3%` of Aerowalk Fact 17; `1–12` live trap nodes per map on Facts 12, 16–21, 23). Add finite imputation + reachability/existence bit flags before any network read (see **F-02**). |
| `game/spot_facts.py:109-110, 558` | **High** | `BEST_MIN` omits `"hazard"` (Fact 22), so `SpotFacts.zone` computes `max(distance to hazard)` as a zone's `"best"`, masking lethal lava/void drops inside the zone. `"hazard"` belongs in a worst-case `min` column (or expose `min_hazard` explicitly) (see **F-10**). |
| `tests/tables/test_spot_facts.py:128-132` | **High** | Tautological test: checks `SpotFacts.zone` by reading `SF.BEST_MIN` from the implementation instead of asserting independent semantic expectations per fact (`CLAUDE.md` Rule 8) (see **F-10**). |
| `game/spot_facts.py:18, 164-177, 424-426` | **Medium** | Sight mismatch vs. `game`: item sight traces to `item_pos` (`15 u` off floor) with `frac >= 1 - 1e-4` instead of `BELIEF_SEE = 1,500 u` with `-24 u` margin (`game_inputs.py:72`); player visibility traces to `8,192 u` (`origin + 4`) instead of `SIGHT_DIST = 4,000 u` (`origin + 8`, `SPEC.md:63`) (see **F-10**). |
| `game/spot_facts.py:199-212` | **Medium** | `fall_drop` (`256.0 u`) treats deep water / jump-pad landings as fall hazards; must be updated and v3 caches rebuilt once `B-16` (`W-100`) lands (see **F-10**). |
| `game/item_rows.py:254-255, 263-266, 291-305` & `tests/tables/test_item_rows.py:275-293, 350-390` | **Critical** | Behind-wall per-pad oracle & `0 ms` reaction delay: marks exact ammo-box, bubble, shard, health, armor, and weapon pads `believed_taken = 1` with `0.000 s` delay even when the pickup makes **no sound** (`game_step.py:240`) or shares a generic category sound (`events.py:65`), violating `CLAUDE.md` Rules 9 & 12 (see **F-03**). |
| `game/item_rows.py:431-439, 515-518` & `tests/tables/test_item_rows.py:392-452` | **High** | (1) `worth` gates on `n_up` for groups (`len(ids) > 1`) while ignoring belief for single items (`len(ids) == 1`), contradicting `TABLES.md:83` on single items and leaking group timers into `Hands` (`HANDS.md:80-81`); `test_item_rows.py:392-428` never tests `worth` on a believed-taken single item. (2) `way_s` outputs raw `1e9` (`WB.NO_WAY`) on live unreachable item rows (see **F-02**, **F-06**). |
| `game/events.py:112, 154, 203-205, 298-321, 340-352` & `tests/tables/test_events.py:159-183, 280-344` | **High** | (1) Active (`mask == True`) rows hold raw `NaN`s in unused/unknown columns and `rel`/`rel_end`. (2) `50 health` writes a behind-wall `ENEMY_TOOK` (`seen = 0`) despite emitting no sound (`_sound_kind` is `None`). (3) Enemy weapon first seen *after* a sound-opened meeting begins (`self.m_w`) is withheld from `r[weapon]` until the meeting closes `3.0 s` after contact ends, and meeting close writes immediately with `0 ms` reaction delay (see **F-02**, **F-03**, **F-04**). |

---

## 3. Verdicts on Every `(proposed)` Item Across the Design Pages

Following `CLAUDE.md` Rule 1, each verdict states the **right design first**, then any **build cost** second.

### `BRAIN.md`
1. **`BRAIN.md:78-79` — Scoring by likelihood and bands, not squared error `(proposed)`**
   - **Verdict: KEEP, with two explicit safeguards.** Multi-modal uncertainty ("enemy is at Mega *or* Rail") collapses to an impossible mid-map average under squared error; bands and mixture likelihoods fix that cleanly. **Add:** (a) a small uniform floor (`2–5%`) and bounded log-spreads (as `teacher/track.py:16-18, 108-115` already does) so a single surprise spawn never explodes log-loss; and (b) a right-censored `> 8.5 s` band so every time-to-event forecast trains cleanly on truth inside `9.6 s` rollouts (**F-07**). *Cost:* ~20 lines in the loss function.
2. **`BRAIN.md:119` — Whether the Brain also reads its own last answers `(proposed: no; its memory carries them)`**
   - **Verdict: KEEP `no`.** Feeding explicit predictions back as inputs creates self-confirming feedback loops early in training; the 512-unit GRU already carries hidden state cleanly. *Cost:* zero.

### `HEAD.md`
3. **`HEAD.md:97-98` — Whether the Head reads weapon rows as rows or only flat weapon inputs `(proposed: as rows; nothing weighs them)`**
   - **Verdict: KEEP `as rows; nothing weighs them`.** Reading the 9 weapon rows through the shared 128-wide weapon reader tells Head directly whether its current loadout reaches the believed enemy distance and has ammo before committing shares and signal to an engagement (`CLAUDE.md` Rule 16). *Cost:* 9 extra keys in Head's 5 Hz cross-attention (negligible).

### `HANDS.md`
4. **`HANDS.md:58` — Turn 61 and pitch 35 keep the teacher's bins and stay side by side `(proposed)`**
   - **Verdict: KEEP for 3.1.** Mouse turn and pitch execute simultaneously over the same 25 ms frame under separable Gaussian hand noise (`game/aim_dice.py`), and matching the teacher's `61` and `35` bins keeps the aim KL pull exact without resampling jitter. *Cost:* zero.
5. **`HANDS.md:102-103` — Whether zoom is an output `(proposed: no; to be checked against SPEC.md)`**
   - **Verdict: KEEP `no` for 3.1 — AND delete dead zoom inputs.** Verified in `SPEC.md:1372-1375, 2589` and `game/game_keys.py:15-16`: `zoom` is forced to `0` for every network seat in `3.0d`, so the teacher has zero live zoom behavior to teach. Per `CLAUDE.md` Rule 7, also remove dead flat inputs `zoomed in` (`col 263`) and `zoom finger free` (`col 265`) (**F-13**). *Cost to note (`CLAUDE.md` Rule 4):* adding zoom in a future run will add 1 binary output head (or fold into aim/weapon) because zoom changes `fov` and effective turn sensitivity.

### `CRITIC.md`
6. **`CRITIC.md:24-25` — Truth given as the same tables of rows as his senses, filled with true values `(proposed)`**
   - **Verdict: CHANGE the column schema while keeping typed entity tables.** Giving the critic structured tables (`items`, `both players`, `weapons`, `projectiles`, `places`) is the right architecture, **but forcing the identical sensory column layout is wrong**: sensory rows carry `belief age`, `seen_gone`, `drop_time_known`, and noisy beliefs, whereas symmetric game truth consists of *both* players' exact positions, velocities, facings, HP/armor, cooldowns, ammo, true item timers (`0` if up, exact `item_t` if down), and active projectiles. Use clean symmetric truth columns for the critic's own table readers (the critic has separate weights anyway, `CRITIC.md:31`). *Cost:* one small truth-table builder (~80 lines) reading simulator arrays directly.
7. **`CRITIC.md:49-50` — Values learnt as a spread over bands, not one number `(proposed)`**
   - **Verdict: KEEP bands (HL-Gauss two-hot categorical cross-entropy), ONLY IF you drop the scalar teacher-critic pull (`CRITIC.md:54`).** Smooth Gaussian-smoothed bands (`~51` bins per head) give bounded gradients and stable value scaling across sharp duel swings without needing value clipping, **provided** they train directly on true bootstrapped returns rather than fighting a scalar teacher pull (**F-05**). Also add `"drops"` to `Items and stack` and put `"rail"` in `Fight`. *Cost:* ~35 lines for HL-Gauss bin projection and expected-value readout.

### `TABLES.md`
8. **`TABLES.md:74-93` — Item table rows and columns `(proposed)`**
   - **Verdict: CHANGE three things before declaring inputs:**
     1. Strip `members_up`, `drop_left`, `drop_time_known`, and belief-zeroing of `worth` from `Hands` so zero timer information enters `Hands` (**F-06**).
     2. Remove behind-wall truth indexing on unseen enemy pickups in `item_rows.py` and apply the `100 ms` human reaction delay to heard pickups/respawns (**F-03**).
     3. Replace `NaN` in `spot_facts` and `1e9` in `way_s` with `0.0`/capped values + explicit `valid` flags (**F-02**).
     *Cost:* ~40 lines in `game/item_rows.py` and the input packer.

### `MELD.md` & `STRATEGY_PLAN.md`
9. **`MELD.md:69-81` & `STRATEGY_PLAN.md:50, 54` — Pulling Head's attention shares to teacher target odds `(proposed)`**
   - **Verdict: CHANGE `HEAD.md` and `MELD.md:79` so unmapped rows neither get crushed to zero nor disable Hands supervision on 82% of early frames (**F-01**).** Use conditional KL across the matched teacher rows, detach `shares` and `signal` inside the Hands pull, feed masked `log_softmax` (clamped `>= -6.0` on live rows) into Hands instead of `log(shares)`, and keep shadowing the teacher on its nearest valid target (`none` out of sight, `EN` in sight) when an unmapped row leads early. *Cost:* ~30 lines in the meld loss.
10. **`MELD.md:101-106` — Pre-train Brain on teacher games before Update 0, then keep training on live truth `(proposed)`**
    - **Verdict: KEEP, adding 20–30% noisy/off-policy coverage games (**F-14**).** Prevents Head and Hands from reading random Brain noise at Update 0 while keeping `CLAUDE.md` Rule 11 intact. *Cost:* generating ~200–500 mixed teacher + noisy-action games offline before the run.
11. **`MELD.md:135-137, 291-295` — Drop `KEY_BUDGET` (Open #1) and delete `CONTACT_HOLD` (`0` in 3.0d, Open #2) `(proposed)`**
    - **Verdict: KEEP both deletions.** `CONTACT_HOLD` is already `0` (`CLAUDE.md` Rule 7 mandates deletion), and `KEY_BUDGET` sits at 99% unused in `3.0d` (`MELD.md:136`); finger holds in `game_keys.py` already enforce human key-rate limits cleanly (`CLAUDE.md` Rule 12). *Cost:* deleting dead code and 1 flat input column.
12. **`MELD.md:142` — Second check record against a mid-run save of `3.0c` `(proposed)`**
    - **Verdict: CHANGE to a mid-run save of `3.0d` (e.g., `3.0d` update 40).** `3.0d` already beats `3.0c`'s *end* `171–29` (`85.5%`), so a mid-run `3.0c` save is too weak and uses incompatible `3.0c` hand/hold settings (**F-14**). *Cost:* changing one checkpoint path in the check config.
13. **`MELD.md:296-299` — Body pull under joint choice: sum `walk` out to 27 odds vs. full joint pull (Open #3) `(proposed)`**
    - **Verdict: CHANGE to 45 live joint bodies (`3 × 3 × 5` respecting `WALK_NO_JUMP`), multiplying the teacher's 4 heads (`fwd × str × act × walk`), folding `(jump, walk=1)` into `(none, walk=1)`, and scoring over full `keys_will_play` equivalence classes on `body`, `weapon`, and `fire` (**F-09**).** Preserves joint walk-movement coupling from update 0 without creating 9 dead outputs. *Cost:* ~25 lines in the action head and KL helper.
14. **`MELD.md:300-301` — Movement keys pulled on the enemy row in and out of sight (Open #4) `(proposed)`**
    - **Verdict: DELETE (already overruled by owner decision `W-083` / `MELD.md:253`).** Movement has **no** teacher pull while the enemy is in view. *Cost:* delete 2 stale lines in `MELD.md`.
15. **`MELD.md:309-313` — Gauntlet ammo column set to `0` with its own "has ammo / infinite" flag on the weapon row `(proposed)`**
    - **Verdict: KEEP.** Feeding `-1` (`SPEC.md:1954` sentinel for infinite gauntlet ammo) into a shared linear weapon-row reader alongside positive round counts (`0..200`) pollutes the linear weight on ammo; `ammo_count = 0` + `infinite_ammo = 1` (or `can_fire_ammo = 1`) is clean. *Cost:* 1 binary column on the 9-row weapon table.
