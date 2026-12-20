# 3.0h: the card (draft)

**Status: a draft for discussion, started 2026-12-15 (`WORKLOG.csv` W-210). Nothing decided except the trip pay's deletion.
Nothing built.** It lays out the approaches to one problem; the owner chooses, and then the card is written for the run.

## The aim, in the owner's words

- "The point of 3.0h is weapons, it always has been. 'stronger' is relative. the existing 3.0d *only* uses LG and that's not fun
  to play against at all. We need more weapons usage, the main three rockets+rail+LG at the least. Without it we cannot progress
  to the meld." (W-209)
- "I really specifically want to kill the reinforcement loop that keeps happening for LG." (W-210)
- "Trip pay out first of all." (W-210)

## Decided

1. **The trip pay is deleted** (`game/game_pay_items.py` `_step_trip_pay`, `_trip_chance`, the term `big_trip`, `BIG_TRIP_CAP`,
   and the copies' measure feeding a weapon's worth in `_big_worth`; rule 7). In 3.0g it was 27% of all pay by size, about 6.8 a
   player-minute paid back and forth to spread 0.39 a minute of pickup pay. Its chance moved with the enemy's true position, which
   he cannot see. Lightning's worth sat at the cap, 0.30, against rail 0.17 and rockets 0.16, so it paid lightning trips the most.
   The flat pickup pay (`BIG_PICK_SEQ` 0.12, 0.16, 0.20, the same for every weapon) and the win judge's part for owning a weapon
   stay, unless the owner says otherwise.

## The loop

Every run since 3.0e ends with more lightning, whatever was meant to bring out rail and rockets. The loop runs through six links.
Each approach below is judged by the links it cuts.

| Link | What happens | 3.0g's numbers (training unless named) |
|---|---|---|
| L1. Practice | The weapon he holds most is the one that gets better | Lightning in hand 0.65 to 0.70 of frames, rockets 0.13, rail 0.04. Lightning accuracy rose 0.53 to 0.65 by update 25; rail stayed 0.37 to 0.40 |
| L2. Every measure reads his present skill | A weapon he plays badly measures worse, so he gets it less, holds it less and plays it worse | Copies given lightning ended +0.24 to +0.65 against his real play, rail −0.05 to −0.74, rockets −0.09 to −0.68, beyond lightning's 768 units too. The price for rail and rockets fell all run, to −0.21 and −0.13. The trip pay's worth (now deleted) favoured lightning |
| L3. The usual pay rewards what wins now | The policy gradient raises what paid this update, and nothing keeps a losing weapon's chance alive | The weapon output's entropy weight is 0.02 x 0.005 (`settings/train30.toml` `ent_heads`, `ent_coef`). With the old weapon rows frozen, the usual pay drove the chooser's last layer from 0 to 22.8 |
| L4. The opponent plays lightning | Against a lightning mirror, lightning really is best; nothing punishes playing only lightning | The opponent in the end check held lightning 0.79 of frames, rail 0.003 |
| L5. Places chosen for lightning | Where he goes and when he fights are learnt with lightning in hand; rail's worth is in places he never takes | Only 11% of weapon moments were in view beyond 768 units (204 of 1,910 at the end) |
| L6. The switch and the habit | A switch costs 0.425 s (W-148), and he goes back | In a weapon copy he fired about 0.7 shots of a given rail; after the release he left it within 1 s in 0.80 of copies of a weapon he owned |

What breaks the loop has to make rail and rockets actually good for him, from places that suit them, or tilt fight pay
moderately and symmetrically (`1 : 0.9` kept) while movement is still bolted `legs`. Crude repricing broke twice—3.0e's
asymmetric lightning cut (`0.25` dealt against `0.90` taken: every check under 40%) and 3.0f's overpaid rail (`RAIL_FLOOR`, rail
in hand 50%, 13-187)—so any pay tilt (`I`) has to stay symmetric and moderate once the win judge's stack shift is counted.

Evidence that he picks up a weapon when he has the skill for it: in 3.0e, while half the rounds had no lightning, rockets were 16
to 32% of his frags in the full-game checks; once those rounds were faded out, 9.5% (W-139). Rail never came in 3.0e, not even in
rounds without lightning, where rockets beat his rail play. And the rail is not the fault: with his present aim a rail would have
dealt 3.2 times what he dealt at 500 to 768 units and 5.2 times at 768 to 1,200 (W-143). What he lacks is the rail fight.

## Possible approaches

Each one says what it is, which links it cuts, what supports it, what would show it wrong, and what it costs to build here.

### A. Weapon rounds, for the whole run

A share of rounds in which only some main weapons exist on the map, for both players, items and damage as normal, never faded:
for example 50% full games, 25% rockets and rail (no lightning or plasma), 25% rail as the only main weapon. He is told which
weapons the round has (3.0e's "the nearest lightning gun exists" input, extended to the three). The round mix is part of the game
in the settings file (rule 6).

- **Cuts:** L1 (rail and rockets get practice), L4 (the opponent in those rounds plays them), L5 (he learns places for them),
  L6 (inside a rail round there is nothing to switch back to).
- **Supports it:** 3.0e's rockets in full-game checks while its rounds ran, gone after they faded.
- **Shown wrong if:** rockets and rail in the full-game checks stay at or under 3.0e's peak, or his lightning hit rate falls under
  3.0d's 0.42. 3.0e lost about six points of lightning hit rate; 3.0g's aim label is the answer to that, and needs approach H.
- **Cost:** 3.0e's code that took the weapons off the map (`game/lgpg.py`) was deleted; it is rebuilt for any set of the three.
  The checks read full games only.

### B. Opponents trained to beat him with rail and rockets

Beside the run, a second network trained only to beat his current saves, holding rail and rockets only (no lightning), and its
saves put into his league. This is the "exploiter" of AlphaStar's league: an opponent whose only job is to find the main player's
weakness. Playing only lightning is the weakness it is built to find.

- **Cuts:** L4 directly, L2 indirectly (against an opponent who rails him from range, the copies measure lightning lower where it
  loses).
- **Supports it:** the league already plays fixed opponents under their own settings (24% of league rollouts, W-115). 3.0e's
  fixed opponents without lightning were its own weak saves, not trained to beat him.
- **Shown wrong if:** the second network cannot beat his saves either, or he beats it with lightning and nothing changes.
- **Cost:** a second learner in the run (machine time; the owner's call), its seat in the league, its checks.

### C. Short (`2.0 s`) weapon copies kept to their end, with zero frame-0 shock and free real-play combos

1. **Keep the given weapon for the whole `2.0 s` (`80`-frame) copy (`g30_weapon_keep = "copy"`, `g30_len_weapon = 80`),** releasing
   early only when the weapon runs out of ammo or the enemy has been out of sight for `1.0 s` (`g30_keep_sight = 40`), and weight
   in-view sightings beyond `768` units `5x` (`g30_weapon_far = 5.0`).
   - In `game/game_hand.py:467`, a switch cannot skip the last shot's reload (`cool = max(cool, fire_cd + 0.425)`). In 3.0g,
     releasing after shot 1 (`t ≈ 0.50 s`) let his frozen 3.0d reflex press lightning on frame 21 in 80 to 93% of copies: after a
     rail (`1.50 s` reload) that locked him out until `t = 2.425 s` (zero lightning shots inside `2.0 s`, ending locked when the
     critic read `cool`); after a rocket (`0.80 s` reload) it locked him out until `1.725 s` instead of firing rocket #2 at `1.30 s`,
     while turning 83% of the copy's learnt frames back into lightning practice.
   - Keeping the weapon across an `80`-frame (`2.0 s`) exchange compares `30–40` lightning ticks against a `2`-rocket exchange or
     `1–2` rails ending unlocked at `2.0 s`, gives `~1.5x` more moments per update, and keeps RL/RG in hand on 100% of their copy
     frames (`4x` more RL/RG aim and trigger training).
2. **Scope `kept_rows` credit (`teacher/train/credit30g.py:91`) to frames `1 .. first_shot` only** (post-shot copy frames stay
   masked out of weapon-key PPO via `KEPT`, with zero push on `chooser`). In real play there is no hold: he learns not to abort a
   switch before shot 1, and once reload ends he remains completely free to combo (`RG -> LG`, `RL -> LG`, `RL -> RG`) if distance
   closed.
3. **Fix the frame-0 win-judge gift shock in `game/match_copy.py:408` (`land`).** Giving an unowned weapon in `land` did not rebase
   `wb_p` or `wh_off` (`game/game_rounds.py:209`), so frame 0 of every gift copy paid `WIN_ADD` (`0.33`) times `judge_v060_wpn.npz`'s
   static ownership jump—which values owning lightning (`0.4485`) `1.54x` higher than owning rail (`0.2922`), even beyond `768` units.
   Recomputing `wb_p` and `wh_off` at the end of `land` starts every copy at zero frame-0 jump.

- **Cuts:** L6, L1 (4x more RL/RG copy frames), and L2 (removes both the double-switch loss and the frame-0 lightning gift bonus).
- **Supports it:** the owner, W-198: a copy is a special place, "a bit crude to get over the initial hump"; real-play combos stay
  intact because `chooser` is never pushed to stay on rail after shot 1.
- **Shown wrong if:** rail and rocket copies beyond `768` units or at close choke points still end below real play once rebased and
  kept for `2.0 s`.
- **Cost:** ~25 lines across `game/match_copy.py`, `teacher/train/copies30g.py` and `credit30g.py`, plus three settings in
  `settings/train30.toml`. Copy slots only (`tests/g30/test_keep_reach.py`).

### D. Credit a weapon by how much he has tried it, not only by how it went

On the copies' credit, a bonus for a weapon in a class of moment that shrinks as his experience with it there grows (its count of
copies), so a weapon he has barely tried is not written off on a few bad copies. This is the count-based exploration of the
bandit literature (upper confidence bounds).

- **Cuts:** L2 and L3, inside the copies' lesson.
- **Shown wrong if:** the bonus spends itself (counts grow) and rail falls back, which means skill never came; then A is needed.
- **Weakness:** it is a push toward what has not paid, so it fights the honest measure until skill catches up; it does nothing for
  L1 on its own. It is not pay from winning, and must fade on its count, never on a clock.
- **Cost:** a counter by weapon and class of moment, the bonus in `credit30g`.

### E. Unblock rail and rocket aim, click trigger, and live exploration

Three concrete bottlenecks starved rail and rockets even when owned:
1. **Supervise rail and shotgun aim across the whole weapon raise (`AIM_LEAD_S`: `0.25 -> 0.45 s` in `game/cf_aim.py:50`).** A
   weapon switch takes `0.425 s` (`17` frames), so `0.25 s` ignored the first `7` frames of pulling out the railgun—the exact window
   a player uses to flick onto the target before the gun can fire.
2. **Release `v3.click` from 3.0d's trigger hesitation (`f30_click_pull`: `0.01 -> 0.001` in `settings/train30.toml:175`).** Pulling
   the click trigger's scores toward 3.0d's reluctant fire rows held rail firing down near `0.21–0.47` shots a minute while owning it.
3. **Modest weapon-key exploration (`ent_heads[6]`: `0.02 -> 0.08`, `g30_credit_floor`: `0.01 -> 0.03` in `settings/train30.toml`).**
   `0.02` let 3.0d's frozen `pi[107:117]` prior push 65% of owned RL/RG options under `1%` chance; `0.08` keeps owned RL/RG sampled
   in real play without forcing random switch spam.

- **Cuts:** L1 (full-raise rail aim + live trigger learning) and L3 (owned RL/RG stay above the `3%` floor until `chooser` learns).
- **Shown wrong if:** unforced switches in fights spike without RL/RG shots per minute rising, or click-weapon accuracy collapses.
- **Cost:** one constant in `game/cf_aim.py` and three settings in `settings/train30.toml`; start save unchanged (`"off = identical"`
  at update 0).

### F. Decouple kit-building from current weapon skill, and pay for completing the three-weapon kit

1. **Stop negative `price` from teaching `head2` to boycott rail and rocket pads:** either **clamp `price_feed` at `>= 0.0`** in
   `teacher/fill30f.py:154` (`np.maximum(0.0, est[:, w])`, matching `h2_seat`'s `0 .. 4` spec at line 204 so `price` signals only
   *"a missing weapon would have helped"*, never *"avoid this pad"*, with **no start-save rebuild**), or delete the `price` input
   outright.
2. **Steepen `BIG_PICK_SEQ` from `"0.12,0.16,0.20"` to `"0.10,0.18,0.28"`** in `settings/game.toml`: every first weapon off spawn
   pays `0.10` equally (no lightning bias), the second `0.18`, and completing the three-weapon kit pays `0.28` (near red armor's
   `0.30`, enough to justify side-room rail routes while staying under mega's `0.35`).

- **Cuts:** L2 in the item choice, and raises three-weapon ownership (`all_three` loaded was `0.05–0.11` in 3.0g).
- **Shown wrong if:** `all_three` loaded stays under `0.20` by update 20, or mega/red shares fall because weapon detours crowd out
  major items.
- **Cost:** clamping `price_feed >= 0` + `BIG_PICK_SEQ` is 2 lines and reuses `start_30g_b_from_30d` directly; deleting `price`
  shrinks `head2`'s input layer (rule 7) and remakes the start save.

### G. The weapon as part of where he plays, not one key press

Rail's worth is in holding range and a sight line; rockets' in closing on stairs and corners. A choice of how to play (stand off
with rail, close with rockets, fight with lightning) made by the head, played out in copies of several seconds. This is the 3.1
head's job (rule 11).

- **Cuts:** L5, and L6 at the root.
- **Weakness here:** the 3.0 stack has no head that chooses a way of playing; building one is close to building 3.1's head.

### H. Needed whatever is chosen: the aim's and bolted heads' protection

3.0g's post-update-40 collapse came from three interacting leaks in the bolted heads and aim throttle:
1. **Mid-update `_aim_budget` shutoff (`teacher/train/ppo_epoch30.py:141`):** `_aim_budget` measured total turn/pitch movement from
   all losses, then shut off `cf_aim` and `g30_aim_pull` near minibatch `280` of `1,080` while PPO ran unopposed for Epochs 2 and 3
   (`turn_fastest` `0.32 -> 0.80`). *(Note: stopping the whole update at minibatch `280` would discard 75% of every update for the
   brain, item picker, value heads and click trigger.)* **Fix:** delete `_aim_budget` (`AIM_STOP`) and run `cf_aim` across all
   `1,080` minibatches at **`f30_level = 0.5`** (half of usual pay's score gradient), keeping per-update turn/pitch movement near
   update 20's `~0.022` without ever handing two epochs to unopposed PPO.
2. **Unbounded `chooser` output (`ch_out` norm `0 -> 22.8`):** `g30_chooser_pull = 0.2` capped individual weights near `5` across 64
   units (`5 * sqrt(65) = 40.3`). **Fix:** center `chooser` across the 9 weapons and bound its output scores smoothly with
   **`3.0 * tanh(cs_c / 3.0)`** (`±3` = `6.0`-logit swing, zero at start) plus `0.01 * mean(cs_c^2)` in `f30_size_cost`, and delete
   `g30_chooser_pull` (`teacher/side30f.py:345`, `ppo_loss30.py:161`). *(Rule 33 note: smooth score cap in place of `PRINCIPLES.md`
   6.3's weight pull.)*
3. **Two hold-fire size-cost holes (`fire_add` blew up `200x`, `0.005 -> 1.08`, driving `trigger_off_the_point.lg` `0.33 -> 0.54`):**
   `f30_size_cost` (`teacher/train/ppo_loss30.py:175`) billed `fire_shared` instead of `fire_add` (leaving `wrow.fire_w[LG]` free to
   grow to `0.73`), and `G30_FIRE_PULL_PFX` (`teacher/train/setup_net30.py:241`) omitted `move_aim.v3.read_hold.` (which grew to
   `3.12`). **Fix:** bill `move_aim_cost` on full `part.fire_add`, add `move_aim.v3.read_hold.` to `G30_FIRE_PULL_PFX`, and raise
   `f30_aim_cost` `0.001 -> 0.004`.

### I. Moderate symmetric weapon damage weights (`1 : 0.9` preserved on enemy hits)

In open corridors with the bolted `legs` network (`0%` crouch, no cover-peek during reloads), `52%` lightning deals `63` raw
damage/s (`~121` raw damage during rail's `1.50 s` reload + `0.425 s` switch) plus `50 u/s` knockback every `50 ms`, genuinely
outscoring `1` rail (`80` raw damage) or unpractised rockets (`~35` raw damage/s) under 1:1 raw damage pay.

Multiply **both** enemy damage dealt by weapon `w` and enemy damage taken from weapon `w` by `DMG_W[w]` in `game/game_pay.py:169`
(booked per weapon in `game/game_weapons.py:288` and `game_weapons_proj.py:220`), keeping health/armor loss, knockback, flinch,
sensory hit feedback `self.fb`, and his own self-splash (`dmg_self`) on raw `1.0` physical damage:
- **`DMG_W = "LG:0.65,RL:1.30,RG:1.75"`** (all other weapons `1.0`), **`DMG_REWARD = 0.0055`**, **`DMG_TAKEN_W = 0.9`**;
- Delete `RAIL_FAR_PAY` (`game/game_weapons.py:207`, keeping `stats["rail"]` counters) and dead `LG_QUIET_COST = 0.0` (rule 7).

Why these exact numbers avoid both 3.0e's collapse and 3.0f's `50%`-rail distortion:
- **Every even trade stays `+10%` net-positive (`1.0 - 0.9`)** on every weapon, preventing 3.0e's asymmetric fight avoidance (where
  dealt was `0.25` against `0.90` taken).
- **Win-judge stack shift included (`~0.006` pay/pt whatever the weapon):** total pay per physical point is `0.0096` for lightning
  (`0.0055 * 0.65 + 0.006`), `0.0132` for rockets (**`1.37x`** lightning), and `0.0156` for rail (**`1.63x`** lightning — well below
  3.0f's `2.3x+` `RAIL_FLOOR` regime). An `80`-pt rail hit (`1.25` total pay) now beats `1.925 s` of `52%` open-corridor lightning
  (`1.15` total pay) where rail hits or combos, and `60`-pt rocket splash every `0.8 s` at `55–60%` hit beats lightning at close
  angles while lightning still wins `350–700` unit open tracking.
- **Neutral total fight scale** once weapon share diversifies (`DMG_REWARD = 0.0055` offsets `LG = 0.65` at a mixed `50/30/15` split).

- **Cuts:** L4 and L2 directly in full games (without deleting weapons from the map or running a second learner).
- **Shown wrong if:** rail in hand exceeds `30%` at close range (`<400` units, overpaid rail) or overall fight engagement drops.
- **Cost:** ~30 lines across `game_weapons.py`, `game_weapons_proj.py`, `game_pay.py` and `settings/game.toml` (rule 21: checks also
  read under 3.0d's start pay settings).

## Considered and not recommended

- **Extreme weapon multipliers tuned to hold today's 85%-lightning mix constant (`LG 0.6 / RG 3.3`), or asymmetric LG cuts (3.0e).**
  Holding update 0's LG-heavy fight total constant forces `RG >= 3.0` (`>2.3x` total pay/pt with the win judge), repeating 3.0f's
  close-range rail spam; cutting dealt without taken makes fights negative-sum (3.0e). If weapon weights are used, keep them
  moderate and symmetric (`I` above: `0.65 / 1.30 / 1.75`, enemy hits only).
- **Inside a copy, pay only the weapon in use** (W-207). In the real-match lightning branch (`83%` of moments) he never switches and
  loses `0`, whereas zeroing post-switch damage in an RL or RG copy subtracts pay while `-0.9 * dmg_taken` still runs—lowering
  `Q(RL)` and `Q(RG)` one-sidedly at `t0`, penalizing legitimate finishers, breaking `pay1 + gamma^L * V(end)` telescoping with
  `critic30g`, and feeding non-game returns to PPO on copy frames (`C` solves mid-copy reversion cleanly without altering pay).

## Two concrete packages to choose between

- **Package 1 — Full-game single-learner package (`C + E + F + H + I`, opened together):**
  Revises combat pay moderately and symmetrically (`I`: `LG 0.65, RL 1.30, RG 1.75` at `1 : 0.9`), keeps `2.0 s` weapon copies on
  the given weapon with rebased frame-0 gifts (`C`), unblocks full-raise rail `cf_aim`, `v3.click` and `8%` weapon-key exploration
  (`E`), clamps `price >= 0` with `BIG_PICK_SEQ = 0.10, 0.18, 0.28` (`F`), and fixes the aim/chooser/hold-fire bounds (`H`). Runs on
  the single trainer in real full games, reuses `start_30g_b_from_30d` directly (`"off = identical"` at update 0), and avoids 3.0e's
  "no-LG flag" transfer gap and a second learner's memory cost (`63 GB` RAM / `15.2 GB` VRAM at full size).
- **Package 2 — Curriculum + exploiter package (`A + B + C + F + H`, opened together):**
  Keeps 1:1 raw damage pay, uses permanent no-LG / rail-only rounds (`A`) to force RL/RG practice and positions, adds a second
  RL+RG exploiter learner into the league (`B`, or count-based bonus `D` if machine memory forbids a second learner), with `C`, `F`
  and `H`.

## Open, the owner's

1. **Which package opens together:** Package 1 (`C + E + F + H + I` in full games on one trainer) or Package 2 (`A + B + C + F + H`
   with weapon-restricted rounds and an exploiter learner), or a hybrid (e.g. `A` + Package 1 without `B`).
2. **If `I` is in:** confirm `DMG_W` (`LG 0.65, RL 1.30, RG 1.75`, `DMG_REWARD 0.0055`, self-splash kept at `1.0`). **If `A` is in:**
   the round mix (sets and shares) and whether `B` runs beside it.
3. **In `F`:** clamp `price >= 0` + `BIG_PICK_SEQ = 0.10, 0.18, 0.28` (reuses `start_30g_b_from_30d`), or delete `price` (remakes
   start save).
4. **From where:** `3.0d`'s end (`start_30g_b_from_30d`, clean of 3.0g's negative `price` and `ch_out = 22.8` drift — recommended),
   or `3.0g`'s update-20 save (`179-21`, lightning hit `0.52`, but already carries `82.6%` LG in-hand and drifted `chooser` / `price`).
5. **How the run is judged:** weapon marks in full games against `3.0d`'s end (proposed: `lg_far_own_rl_rg` `< 0.20` down from `0.81`;
   in-hand `LG < 0.55, RL > 0.22, RG > 0.10`; rockets at least `15%` of frags; at least `2.5` rail shots a minute owning it;
   `all_three` loaded at least `0.20–0.25`; `turn_fastest < 0.36` to update 100), with a win floor he sets (e.g. `>= 65%` vs `3.0d`).

## Research check

- Count-based exploration and upper confidence bounds: Auer, Cesa-Bianchi and Fischer (2002); Bellemare et al. (2016).
- League training with exploiters that target the main agent's weaknesses: Vinyals et al. (2019), AlphaStar.
- Entropy kept as part of the objective: Haarnoja et al. (2018).
- Copies of the game played on, from saved states with the same dice: the "vine" procedure of TRPO (Schulman et al., 2015), as 3.0g.
- 3.0e (W-115 to W-121, W-139), 3.0f (W-183, W-184), 3.0g (W-197, W-198, W-206 to W-208).
