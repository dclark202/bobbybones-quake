# 2.3c: he takes every easy item he sees

**Approved by the owner, 2026-11-25.** On the aim: "go back to basics ... picking up *all* of the items - he will frequently leave up
small hp bubbles or ammo packs or armor shards when he should take them, even walking right by them"; "picking up weapons - again
walks by weapons or ammo"; "not getting 'stuck'"; "he should understand that picking up stuff is just how you play the game"; "a
constant read out for 'danger' ... as % chance that he would win a fight, along with other diagnostics". On the proposal: "Items 1-2
yes" (every item in the item picker's list; small items above 100 paid as denial); "were just going to do full games and pro starts
no movement rounds. I just want to see him actually getting all of the easy items in his view"; then "Yes to all, write card build and
start" (the pass mark below, 12 hours, a monitoring session running before the start). 2.3b (races against the clock) is scrapped
and was never run; this is the next attempt of family 2.3, with a new aim.

## The owner's page

| | |
|---|---|
| **Started from** | 2.2e's end (`data/sim_runs/duel_gru_2_2e/keep/policy_end_22e.pt`, update 88, with `opt_end_22e.pt`), on aim4. Nothing from 2.3a or 2.3b. League: 2.2e's anchors, its end as an anchor, its last 8 snapshots. Control = 2.2e's end; long-term control = 2.1d's end |
| **The aim** | He takes the easy items he sees: small health and armor, weapons he lacks, ammo he can use. He stops getting stuck. A constant readout of his fight odds and danger |
| **Training** | Full games and the pros' mid-game starts, as 2.2e. No races, no movement rounds, no rail drill |
| **What is new** | (1) the item picker chooses every item; (2) every pickup pays; (3) the pay for getting closer to his chosen item is back; (4) one value estimate per pay part; (5) the readouts and the mind-view diagnostics; (6) a jump needs its own press |
| **Pass mark** | Easy items taken: at least 70% at the end (2.2e's end: 39% of 6.9 a player-minute, 200 games; the rocket launcher and lightning gun when he lacks them already 82-83%, so the mark is within what he does for items he values). Weapons and ammo he lacks: taken clearly more than at the start. Stuck seconds: down. Games: at least level with 2.2e's end. Any check under 40%: MAJOR, to the owner at once |
| **Checks** | 200 games every 20 updates and at the end against 2.2e's end; every fourth also against 2.1d's end. Both seats aim4 and `AUTO_HOP=0` |
| **Length** | 12 hours (owner) |
| **Monitoring** | A separate monitoring session, confirmed running before the start counts as done (`MONITOR.md`) |

**"Easy item"** (the pass mark's measure, the same on the start and every check): a pickup that is there by what he knows, would give
him something now (health or armor below its cap, a weapon he lacks, ammo for a weapon he holds below the cap), is in his view (view
cone, line of sight), costs at most half a second of detour from his way to his current target, while the enemy has not been in his
view for 2 s. Taken = picked up before the detour passes 1.5 s, the item is gone, or he dies.

## Why the earlier attempts left the small items (measured, 2.2e's last update and the code)

- Small items passed within 1 s of travel: about 7.6 a player-minute; taken: bubbles 33%, 25 health 16%, 50 health 7%, shards 28%,
  green armor 29%. On 11-01, before b1.2c: 25 / 20 / 0 / 18 / 31%. Flat through three attempts: the small items as the hands' inputs
  (b1.2c), the pay by the point (b1.2d), the inputs brought to full size (1.8).
- **What all three shared: nothing chooses a small item.** The item picker's list held the big items, the big weapons, places and the
  enemy. The small items were left to his hands to take in passing, and the hands' pay is mostly frags and damage, beside which a
  bubble's 0.02 is lost. Rule 8: the structure changes, not the size of a pay.
- **The pay said most of these items are worthless.** Only the first of rocket launcher, lightning gun or railgun in a life paid
  (0.10); the second and third, the shotgun, grenade launcher, plasma gun and heavy machine gun paid 0; ammo paid 0 everywhere and the
  judge reads no ammo. A bubble above 100 nets about 0 after the decay is charged back.
- **The pay for getting closer to his chosen item was off** (`--item-reward 0` sets its worth to 0): nothing paid him for getting out
  of a dead end before he reached an item.

## The changes, opened together

| # | Change | Size and dial |
|---|---|---|
| 1 | **The item picker chooses every item.** Its list keeps every row it has (big items, big weapons, places, the enemy with the aggression lever) and gains 8 rows: the 8 nearest pickups by travel time that would give him something now, by what he knows: small health and armor places (bubbles or shards within 200 units count as one place, as the hands' small-item inputs group them), the weapons he lacks, ammo boxes for weapons he holds. Each row is scored by one shared scorer from that pickup's own numbers (what it is, where, seconds of way, detour from the way to his current target, there by his knowledge, what it gives him now) and the picker's state. A chosen row is tied to that item's place until he takes it, it is gone, or he chooses again; taking it ends the choice at once (as a weapon does today). The held dice of a trip apply to the new rows as to any row; the slow plan's pull covers only the old rows (the new rows' identity moves as he moves) | Shut at the start (proven: the same actions as 2.2e's end), opened from update 0 to 10 (live `NEAR_ROWS`, 0 → 1). Learns from the item picker's own pay (items + win chance) from update 0. The decay on the scorer's output from the moment it shares the list (rule 13); its size logged and flagged over 40 |
| 2 | **Every pickup pays, zero-sum** (what he gains, the enemy loses). Health and armor below 100: as now, 0.004 a point. **Small items above 100** (bubbles, 25 and 50 health, shards, green armor): 0.002 a point and **no charge-back as it decays** (denial). **A weapon he lacks**: 25 points at 0.004 = 0.10, every one, every life (replaces the old first-big-weapon pay). **Ammo for a weapon he holds**: the rounds gained above the most of that weapon's ammo he has held this life, a full ammo box = 10 points (a weapon's own pickup counts its ammo the same way when he already holds it). Mega, red armor, yellow armor: unchanged | One live scale `SMALL_W` on everything but mega, red and yellow: **1**. Measured on 2.2e's end (200 games): the easy items in his view would pay 0.48 a player-minute at 1, he takes 0.21 of it; the mega, red and yellow he collects pay 0.71 (by their points: `ITEM_FLAT` is not paid when the table by the point is on). At 1 the small pickups are already two-thirds of the big items' pay in the item picker's channel; no raise |
| 3 | **The pay for getting closer to his chosen item is back** (the existing way pay): new ground on the way to the item he chose pays, spread along the way, on a running best within the trip; given up, it is taken back. Nothing for the way to the enemy or to a holding place, as before | A trip's worth = what the pickup would pay him by the table when he chooses it (points he would gain x the rate, 0.10 a weapon lacked, ammo by its points); half of it spread along the way (`--intent-seek 0.5`; in 2.2e the worth was 0 because `--item-reward 0`); paid to the hands only |
| 4 | **One value estimate per pay part**: items (pickups, the way pay), combat (damage, frags, deaths), win chance (the judge). Each part's own baseline and advantage; the advantages summed. For the hands and for the item picker (its parts: items and win chance) | At the start the combat output carries the old value and the others are zero (the actions identical). Each part's explained variance logged every update |
| 5 | **Readouts, read by nothing that plays**: **fight odds** (his chance of not dying first if a fight starts now: 1 minus the tracker's `fo_lose`) and **danger** (his chance of being fragged within 5 s: the tracker's `idie5`). Both are 2.2a's tracker outputs and still learn in 2.2e (its own optimizer under `--fight22`); the build checks their labels and calibration. The old fight-outcome aux head (labelled only with the enemy in view, stale since v0.6.0) is switched on beside them for comparison. Exported with the network and shown all the time in the mind view beside: his top 3 item choices with scores, ammo by weapon, the three value parts, a stuck flag, each jump marked as gaining speed or height or not | Aux weight as the existing heads; no gradient into the shared layers (`--aux-trunk 0`) |
| 6 | **A jump needs its own press** (`AUTO_HOP=0`, owner 10-19): in training, the league, both seats of the checks and the export | |
| 7 | Unchanged from 2.2e's end: the aggression lever, the pay split, the judge that reads the items (its scale re-measured for the item picker's new flat pay, rule 14), aim4, `KEY_RATE` 8, rail pickup pay 0, far-rail pay 0.2. The rail drill and races off | |

## Reported every update (and in the monitor's hourly line)

- Easy items: passes a player-minute and taken share, by kind (bubbles, 25 h, 50 h, shards, green, each weapon lacked, ammo) and by
  stack under or over 100; the same within 1 s of detour; the old `sm_pass` beside it.
- The item picker: share of its choices that are the new rows, trips to them completed, its scorer's output size.
- Stuck seconds a player-minute by map, and the top places (the definition: alive, the enemy out of view 2 s, the same target, no new
  ground on its way by 0.25 s for 4 s).
- Pickup pay a minute by kind; the way pay; each value part's explained variance.
- Fight odds and danger: how well their odds match what happened (by tenths).
- Frags, damage, megas and red armors a minute; take-offs a minute and the share that gained speed or height.

## Equilibrium in self-play (rule 9)

Every pickup is zero-sum, so two copies race for every item on their side of the map and take the other's small items when they can:
what the guides call stacking on the weak side and starving the rival (DUEL_STRATEGY.md 1.1). Fights happen at items, as in real duel.
**What could go wrong:** (a) he avoids fights to collect: bounded by the spawn timers (small items 25 to 35 s, weapons 5 s, ammo 40 s)
and by MEASURE_M3's sizing; the checks show it as lost games and fewer frags; (b) he sits on a weapon's place (5-second respawns): a
held weapon's pickup pays only ammo above his best this life, so once stocked it pays nothing; (c) a fire-and-refill loop: the same
running best stops it; (d) bubbles above 100 farmed: at most their points a spawn, 0.002 a point. **Pathology check:** a frag can never
pay less than before (pickup pay is never charged for a death); no sign flips (every new pay is a gain for the taker, the same loss
for the other); lopsided games: the leader collects more, as in the real game, and the judge's win pay is unchanged.

## Red team: what is set by hand or assumed

| Part | Set by | Alternative measured or considered |
|---|---|---|
| 8 new rows, nearest by travel time | hand (the hands' small-item inputs use 8) | all places of the map as fixed rows: more rows, and most far ones are never worth it |
| A weapon lacked = 25 points | the code's own convention (`pts_` for a new weapon) | the judge refitted to read every weapon: it reads only the big three and would take a refit |
| Ammo box = 10 points, on a running best | hand; the running best is the standing rule for progress pay | the judge reading ammo: not fitted today |
| Denial above 100 at 0.002, no charge-back | owner (decision 2) | keep the charge-back: bubbles above 100 stay worth nothing |
| `SMALL_W` 1 | measured on 2.2e's end: the in-view easy items already two-thirds of the big items' pay at 1 | a larger scale: the items known there but not seen would pay 1.98 a minute at 1, more than the big items, so a raise risks collecting over fighting |
| Way pay share 0.5 | hand: the way is felt every second without doubling the item | 1.0 (its old value: the way paid as much as the pickup) |
| The new rows outside the slow plan's pull | decided from the design's intent: the slot rows change identity as he moves | a pull on the bound place: a new plan output; later if the pull blocks detours |
| Opening over updates 0 to 10 | hand (a size meant to change behaviour, owner 11-18) | |
| Easy item: 0.5 s detour, enemy out of view 2 s | hand: the owner's "easy items in his view" | 1 s detour reported beside it |
| Stuck definition (4 s with no new ground) | hand | |

**Volunteered weaknesses.** The slow plan's pull may hold him on a big item's trip and stop quick detours: the new rows' share and
trips completed show it from the first updates. The way pay goes to the hands, the pickup pay to the item picker: if the item picker
chooses a pickup the hands cannot reach, the hands are not paid and the item picker learns it is worthless (the stuck spots). **Stuck, measured on 2.2e's end (200 games):** 0.82 s a player-minute stuck on the way, 1.28 s
stuck at the target (waiting or holding). The simulator shows the owner's Blood Run yellow armor dip (the map's top cells, moving
200-280 u/s with no ground gained), the Furious Heights ledge and the Toxicity slime pit; Hektik only a little; **not** Aerowalk's
bottom level (0.14 s a player-minute). He uses Toxicity's teleporters (about 2 a minute). Two kinds no pay can fix: on Aerowalk 56% of
the stuck time has **no way at all** to the red armor from where he stands (the walking map lacks the link), and on Sinister one spot
(704 64 64) holds him standing for 125 s per 100 player-minutes. The build diagnoses these; a defect of the walking map is fixed as a
correctness fix under its own switch and recorded below. Aerowalk's bottom is a real-game problem only: a physics comparison on a
server after the run. Speed and strafe jumping are not paid; only the race for items
pushes them.

## Research check (docs/research/README.md)

1. **The game**: item respawns, caps and decay (MECHANICS.md items; DUEL_STRATEGY.md 1.1 "mega 35, armor 25, weapons 5, ammo 40"). The
   simulator's known mismatches that touch this: "the weapon already held pickup and ammo caps" (MECHANICS.md section 7): ammo pay
   follows the simulator's caps; to compare on a server after the run.
2. **What wins**: small items are stack ("2 YA = 1 RA", out-of-control players build 100 to 150 armor from yellow, green and shards in
   25 to 30 s) and taking his away is half of it (DUEL_STRATEGY.md 1.1; out of control: "restock", 2.2). Works against: nothing
   listed, if fights are not given up for items (equilibrium (a)).
3. **The player's view**: he chooses by his knowledge of each item (the item belief, seen and heard), as a player does; no timers for
   small items (owner 11-01).
4. **In and out of control**: out of control, the weak side's small items rebuild him; in control, he takes the other's. Exploit
   risks: sitting on a weapon's place (guarded), fight avoidance (sized, checked).
5. **Self-play**: the equilibrium above; the league's 2.2e snapshots do not collect small items and lose stack to him if it works.
6. **Bot precedent**: the Quake III bot's long-term goal with nearby goals taken when the detour is small (BOTS.md, the Q3 bot
   section); the JueWu multi-head value (BOTS.md, MOBA section; idea 5 of section 13); VizDoom agents paid small rewards for pickups
   (BOTS.md 3.2).
7. **Rule 10**: no pro number is a target; the pass mark is the owner's own ("all of the easy items in his view").

## Principles (docs/design/PRINCIPLES.md)

Follows 1 (the owner's description of the player: everything on the way is taken), 2 (the item picker is an item picker; it gets all
the items), 6 (shut at the start, proven identical, opened on a live dial), 7 (one list, no modes: a pickup is a row like any other),
8 (each decider paid for its own job: the item picker for items and win chance). Breaks none knowingly.

## Decided from the design's intent (rule 7)

Recorded by the build (2026-11-25/26; BUILD.md has the tests):

1. **A row's choice is the intention "nothing" with the place bound.** The intention column's value 17 + k picks row k; the simulator binds the
   place of that row as the rows stood when they were made (env.near_c). His way's goal is the place's own route row (the places are added as
   route goals in every route field a game reads: the walking map's, JUMP_OPEN's, RJ_OPEN's). The hands' target inputs are a target's (the way's
   seconds, the next step, "there" by his knowledge); no one-hot column names a pickup, so for a bound place the one-hot of "nothing" is cleared
   (all its columns 0). The intention list stays 17 long: no network input changes size.
2. **The rows are made at each keep reading** (by the simulator on the frame before it, as the fight options') and held until the next; a choice
   between readings (a trip's end) binds by the held rows; a row whose place is no longer of use is "gone" at once.
3. **A trip to a row ends** when he takes one of the place's items (done, read anew at once, as a weapon taken), when the place is gone by his
   knowledge or would give him nothing now (gone), when he chooses again, or at his death. The way pay given up on a row is taken back as any.
4. **The held dice of a row are held by its place** (a table of Gumbel numbers by candidate, drawn at the trip's draw), so a row that moves to
   another slot keeps its number. They come from a stream of their own (the 17 targets' numbers untouched).
5. **At NEAR_ROWS 0 the rollout draws the target from the 17's own distribution** (a draw from the list with the rows at -inf is not the same
   draw under one seed, proven in near_ident.py; its log-probabilities are, to the bit).
6. **The rows' scorer learns in a term of its own** (the item picker's clipped term on the same frames and advantage, every other part of the list
   a number), from update 0: 2.2e's command holds the item picker's own term for its first --h2-choice-warm updates; that window and 2.2e's other
   start windows are over in 2.3c (--h2-choice-warm 0, --lev-from 0, --h2-wadd 0, --fgt-gate 0, as 2.3a: 2.3c starts where 2.2e ended). The
   scorer has its own Adam (--near-lr 1e-4, the hands' rate) and the decay H2_L2 on its three layers from the first update; its size (the valid
   rows' scores less their mean) logged every update and flagged over 40.
7. **The league's seats never play the rows** (their logits -inf), nor the controls in the checks (old networks without a scorer).
8. **The scorer reads**: the item picker's state the outputs read (held from its tick) and each row's 24 numbers (kind, place in his view's frame,
   the way's seconds, the detour, there, the points it gives, what it would pay by the table, in his view now, valid). One hidden layer of 64.
9. **A weapon he lacks pays the weapon only** (0.10); its rounds raise his best of that ammo. **Ammo for a weapon he does not hold pays nothing**.
   **His best of each ammo** is the most he has held this life (kept every frame, reset at a new life). **The big weapons' order pay**
   (BIG_PICK_SEQ) is not paid under PICK23 (the card: "replaces the old first-big-weapon pay").
10. **The way pay's worth** at the choice: the mega, red and yellow armor by their points at the table's two rates (not scaled by SMALL_W: they are
    unchanged items); a big weapon he lacks 0.10 x SMALL_W, one he holds by its rounds above his best; a row its own pay by the table.
11. **The hands' items part** counts the item group's pay (the old item terms, pick_small, pick_weapon, pick_ammo) and the way pay and its
    claw-back; the win part the win terms; combat everything else (damage, frags, deaths, the near misses, every shaping term). The long value v2
    is kept as it is (another horizon, not a pay part). The item picker's parts: items (its v) and the win part x --win-scale-items (h2vw).
12. **The checks** count the easy items and stuck seconds of his seats only (duel_eval's ez_who); in training the counters count his counted
    seats (the even ones) only.
13. **The readouts in the mind view**: fight odds shown only when he is alive and a fight is on (the enemy in his view or seen within 1 s), with
    beside it his chance of winning a fight that ends in a death (p_win / (p_win + p_lose)): the build measured that 1 - fo_lose counts getting
    away as success (readouts/calibration.md). Danger shown while alive.
14. **Take-offs that gained speed or height**: at the landing his speed over the ground 10 u/s or more above the take-off's, or 16 units or more
    higher.
15. **Ammo by points for the rows' "what it gives"**: a full box = 10 points of the rounds he would gain above his best (a held weapon's pickup:
    its rounds the same way).
