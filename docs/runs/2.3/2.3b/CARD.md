# 2.3b: speed, the standard jumps and rocket jumps, by racing against the clock

*Owner, 2026-11-24, on 2.3a: "this run is shit". On this proposal: "he has only one movement network. we may need to raise the number
of keypresses per second, that's fine. 200 games every 20 updates, we had already established this as precedent"; "go ahead and read
the pro demos now for max key presses and just set it to either 8 or whatever comes out as a reasonable amount. I will let you start
this now and run until 8am tomorrow. I want rocket jumping to be part of it though".*

**Words.** A **course** is one race run, from a start spot to a destination (2.3a called it a "leg"; "legs" is the name of his one
movement network and is not used for anything else here). The **walker** is the scripted player that walks the shortest way without
jumping for speed; its time on a course is the yardstick.

## The owner's page

| | |
|---|---|
| **Started from** | 2.2e's end (`data/sim_runs/duel_gru_2_2e/keep/policy_end_22e.pt`, update 88, with `opt_end_22e.pt`), on aim4. The league: 2.2e's anchors, its end as an anchor, its last 8 snapshots. Control = 2.2e's end; long-term control = 2.1d's end. Nothing from 2.3a |
| **Aim** | He gains speed on trips, makes the jumps that need no weapon (strafe jumps, Aerowalk lightning gun to red armor, Campgrounds bridge to rail), rocket jumps where they save time, and carries it into games |
| **How** | Races alone against the clock, 20% of his learning frames; paid each frame for the travel time he cuts, less a cost for the time spent |
| **Not in this run** | The plasma climb; his race times feeding the item picker (2.3c) |
| **Pass mark** | Level or better against 2.2e's end in games; his course times under the walker's; trip speed in games up |
| **Length** | Until 08:00 on 2026-11-25 (owner) |
| **Monitoring** | A monitoring session confirmed running before the start counts as done (`MONITOR.md`); every MAJOR line reaches the owner at once; the run is never stopped by anything but him |

## Why 2.3a failed (the postmortem: `../2.3a/POSTMORTEM.md`, and two outside reviews)

- Speed was paid only as won or lost at a course's end, against a time the random start largely decided: no pay reached the frames
  where he accelerates. He went from 1.10 to 1.06 of the walker's time in 92 updates.
- Race frames paid about ten times what game frames pay into one value estimate of the hands that could not tell them apart; games
  fell to 41% against the start (cause not yet proven: the tests below).
- Rockets were in every second course of hands that cannot tell a race from a game: the rocket launcher's share in games fell.
- His own times fed the item picker from the first update; the reference times were refreshed once in the whole run.

## The changes, opened together

| # | Change | Size and dial |
|---|---|---|
| 1 | **Races**: 60-second stretches, every seat alone, course after course (2.3a's machinery) | 20% of his learning frames, live dial `RACE_P` |
| 2 | **The pay on a race frame**: A x [ (remaining walking time before - after) - K x frame time ], K = the course's walker time / its reference time. A finished course sums to A x K x (reference time - his time): every second saved pays the same at any speed. A death, lava or the time limit: the clock cost of the remaining time to the limit is charged at once, so finishing slowly always beats dying. No won-or-lost pay, no discount inside the potential | the only pays on race frames: this and his own damage |
| 3 | **The reference time** of a course: the rolling median of his own last finished times on it, from the training races' own log, refreshed every update; the walker's time until the course has 8 finished runs. No separate measurement job | counted and asserted: the simulators re-read it every update |
| 4 | **The size A** is measured on the start's games: race pay a racing minute (mean absolute) = the hands' flat pay a game minute | `race_scale_23b.json`; reported with "the seconds a 50-damage rocket jump must save to pay" |
| 5 | **In the air** the remaining time holds its take-off value until he lands (2.3a read the floor below: crossing a gap was charged) | the farm test |
| 6 | **The courses** (about 200 a map, fixed list): items and floor spots as 2.3a; **long open courses** of 800 to 1,500 units; **Aerowalk lightning gun to red armor and Campgrounds bridge to rail are trained courses**; **rocket courses** (a quarter): a destination at least 64 units above the start within 400 units across, or one the walker cannot reach. Start speed drawn 0 to 600, any yaw, pitch level to straight down | no course from the pros' data but the bridge's start (a fact of the map, as 2.3a) |
| 7 | **Loadout**: on rocket courses the rocket launcher in hand with 10 rockets, health 100 to 200, armor 0 to 150. On every other course the machine gun only, health 100, armor 0. No plasma | |
| 8 | **Who learns from a race frame**: the hands' keys, jump and view on every course; **fire only on rocket courses; the weapon key never**. The item picker, the lever, the brain, the win value: nothing (as 2.3a, proven by the gradient probe). No race signal in the hands' inputs | |
| 9 | **A value output of its own for race frames** (the hands' game value never sees a race frame's pay); advantages scaled separately for race frames and game frames | identical at the start for games: the new output starts at zero and is read only on race frames |
| 10 | **Own damage** on a race frame costs what damage taken costs in games (not scaled by A) | |
| 11 | **Key changes a second** (`KEY_RATE`, now 8): set from the pros' own measured rate while they strafe jump: the 95th percentile of their 1-second windows at over 400 units a second, rounded up, never under 8. One value for training, the league, both seats of the checks, and the export | measured before the build (`key_rate_23b.json`) |
| 12 | **A jump needs a press** (`AUTO_HOP=0`) stays, as 2.3a (owner 10-19) | |
| 13 | **The item picker untouched**: the walker's travel times (`RACE_OWN` 0). The rail drill off; rail pickup pay 0, far-rail pay 0.2; the lever, the pay split, the judge that reads the items, aim4: as 2.2e ended | |

## Before the start

**The cause of 2.3a's fall** (each sized for a first answer in half an hour; reported, and a cause this design does not remove comes
to the owner before the start):
1. The hands' value error on game frames (explained variance, split by enemy in view or not): 2.3a's updates 10, 30 and the end
   against 2.2e's end, on the same recorded games.
2. 2.2e's end against itself, 200 games, with the item picker's travel-time change of 2.3a on (2.3a's start table) and off.
3. Weapon and fire outputs on matched game states: 2.3a's end against 2.2e's end.
4. Why the lever rose in 2.3a's first ten updates (0.23 to 0.75 when ahead): the settings 2.3a set to "where 2.2e ended"
   (`--h2-choice-warm 0 --lev-from 0 --h2-wadd 0 --fgt-gate 0`) against what 2.2e's last update actually played.

**The design's own checks:** the hands' inputs carry his own horizontal speed, the direction of his velocity against his view, and
ground contact (if one is missing it comes to the owner: a new input is a design change); what the 54% "refused key changes" counts;
the old consistency fault (2.2e had 0.0100 at update 15): where it comes from.

**Physics:** the simulator against the real game on a pressed jump (flat, stairs, a ledge), the Aerowalk circle jump, bridge to rail,
a rocket jump onto a ledge: the same key and view sequence replayed in both on a private local server. A mismatch stops the build and
goes to the owner. If the replay cannot be built, the owner decides whether the run starts without it (he started 2.3a without).

**Technical:** off = bit-identical by fixed-seed replays (races at share 0, the new value output unread, `KEY_RATE` and `AUTO_HOP` as
2.2e); the start answers as 2.2e's end; the farm test on the new pay (standing, jumping in place, circling, off a ledge and back,
dying at once: none nets above 0, dying is the worst); the gradient probe (race frames reach keys, jump and view; fire on rocket
courses only; the weapon key, the game value and every other part 0); the reference times refresh in the trial; settings check against
2.2e's command; live accept; dry run; two updates at full size; one 200-game check timed beside the trainer (it must finish inside
half of 20 updates).

## Checks and readouts

- **200 games every 20 updates** and the end against 2.2e's end; every fourth also against 2.1d's end; both seats aim4, `AUTO_HOP=0`
  and the run's `KEY_RATE`. Under 40%: MAJOR, to the owner at once.
- Every update, from the training races: his time over the walker's by map and by course kind; the long open courses' top speed; the
  two named jumps made; rocket courses made by a rocket jump and the health spent; courses lost by death or time.
- Every update, in games: speed on trips, the share over 320 and over 400, take-offs a minute, rocket jumps a game and their
  damage, the rocket launcher's share in hand and of frags, hit rates, the lever by state, the hands' value error.
- Alarms (reported, never a hold): a hit rate 5 points under the start's; the rocket launcher in hand under 22% (the start: 28%);
  self-damage in games over twice the start's; the lever when ahead over 0.8; his time over the walker's not under 1.0 by update 30.

## Red team

| Hand-set or assumed | The measured alternative | Watch |
|---|---|---|
| 20% share | none | hit rates, the checks |
| A sized to the game's flat pay | none found; too small and nothing moves (2.3a's lesson in reverse) | his time over the walker's by update 20 |
| The take-off value held in the air | reading the floor below (2.3a) | pay arrives at landing; a fall to a worse floor is charged at once: courses lost by falling |
| Start speeds to 600 | to 320 (2.3a) | times on courses that start slow apart from those that start fast |
| The reference = his median of the last finished runs, 8 needed | a fixed walker pace | a course whose median stops falling; the mean race pay drifting from 0 |
| Rocket courses with the launcher in hand, fire learning there | none: without fire he cannot rocket jump | **fire with no enemy in view in games; rocket jumps a game and their damage; this is the bleed 2.3a showed, cut down but not removed** |
| Own damage at the game's price against A | none: together they set what a second is worth in health | "the seconds a rocket jump must save": if no rocket course saves that much, no rocket jump will be learnt, and it is said before the start |
| `KEY_RATE` at the pros' 95th percentile | the pros' median | key changes a second he actually uses |
| No race signal to the hands | a signal to the policy | trip speed in games, not only in races |
| The pros | used for one human limit (key changes) and one map fact (the bridge's take-off spot); never a target | |

**Pay pathologies:** game pay is 2.2e's, unchanged; the build re-runs the frag checks on the start's games. Race pay is exactly 0 on
game frames; no game pay on race frames but own damage.

**Where self-play leads:** in races, the fastest line he makes reliably, a rocket jump only where the seconds saved outweigh the
health at the game's price. In games nothing new is paid: faster hands reach items sooner, and two copies that both rotate faster
contest the big items sooner.

## Research check

1. **The game**: strafe and circle jumps come from the game's ground and air acceleration (MECHANICS 4.2), rocket-jump push and
   damage fitted within a point (4.3); the simulator is not yet compared with the game on a pressed jump: the physics check above.
2. **What wins**: reaching red armor and mega first serves the stack (DUEL_STRATEGY "Principles distilled"); health spent on a
   rocket jump works against it and is priced.
3. **The player's view**: nothing new is perceived; own speed and ground contact are what a player feels (checked in the inputs).
4. **In and out of control**: faster rotation serves both; no camping exploit, races pay nothing in games.
5. **Self-play equilibrium**: above.
6. **Bot precedent**: BOTS.md section 6 (Sony GT Sophy): a time trial with per-frame progress pay learnt beside the other scenarios,
   the closest precedent and the form taken here; section 7.3 (Ubisoft La Forge): movement beyond a navigation mesh from a goal and
   own senses. AlphaStar's league (section 5) is not used for the reference time: it is his own median, not a past save.
7. **The pros**: no outcome of a pro's choice is a target or a pay. One human limit is set from them (key changes a second).

## Principles (docs/design/PRINCIPLES.md)

Follows 1 (a time trial is how a player learns movement), 8 (the hands are paid for the hands' job), 6 for every change but two:
**breaks 6** for `AUTO_HOP=0` (as 2.3a; its cost at update 0 was measured there: none) and for `KEY_RATE` if it rises above 8
(measured at update 0 by the build: the start against itself with it on and off).

## What it rests on, and what would make it fail

It rests on per-frame pay for speed being enough for him to find the strafe-jump pattern from hands that already hop 17 times a
minute, and on a rocket jump saving more seconds on some courses than its damage costs. It fails if walking straight stays the best
he finds (then the inputs or the key limit, both checked first); if the simulator's jumps are not the game's; if fire learnt on
rocket courses carries into games as shots at the floor; if 2.3a's fall came from something this design does not remove.

## Not verified at the time of writing

The cause of 2.3a's fall; the inputs; the key limit; the simulator against the game; whether any rocket course pays at the measured A.

## Decided from the design's intent (recorded; the owner can overrule)

The plasma climb left out (he asked for rocket jumping; both reviews advise against the climb now); "a jump needs a press" kept; no
automatic stop (hard rule 3); the course mix; 8 finished runs before a course's own median is used; the alarms' sizes; the 95th
percentile for `KEY_RATE`.
