# 2.3a: movement learnt by racing

*Owner, 2026-11-23: "Well 2.2 has had very mixed success. I think it's time to move to something different for a little bit - let's go
back to the movement mechanics and get those ironed out. Specifically, I want him to learn how to do all of the standard pro strafe
jumps, most importantly the jump to red armor on aerowalk. And in addition he needs to learn rocket jumping and possibly even plasma
crawling along a wall. This will be the thing we get him to learn in 2.3." On races in place of per-jump drills, a jump needing a
press, plasma climbing in from the start: "yes, yes, yes." On the proposal: "build and start now, it can go until 8am tomorrow. rail
drill off (keep it off for now). 20% race share. if that looks good build it and start when it's ready".*

## The owner's page

| | |
|---|---|
| **Started from** | 2.2e's end (`data/sim_runs/duel_gru_2_2e/keep/policy_end_22e.pt`, update 88, with `opt_end_22e.pt`), on aim4. The league: 2.2e's anchors and its last 8 snapshots, the control = 2.2e's end |
| **Aim** | He gains speed on trips, makes the standard jumps (Aerowalk lightning gun to red armor first; Campgrounds bridge to rail), rocket jumps and plasma climbs, and uses them in games |
| **How** | Races against his own earlier times; only the hands learn from them. No jump is named, nothing is copied from a network or a script, nothing from the pros |
| **Pass mark** | Level or better against 2.2e's end in games, and the movement readouts up (below) |
| **Length** | Until 08:00 on 2026-11-24 (owner); the trainer stops after the first save past that time |
| **Monitoring** | A separate monitoring session from update 1 (`MONITOR.md`) |

## Why races (what every earlier attempt shared)

Every earlier attempt (v15's jump runs, v0.3.6 and v0.3.7's rocket-jump runs, the 10-29 and 11-05 plans) started him at the beginning
of a named jump and paid only for landing. He never lands one by chance, so there was nothing to learn from: Aerowalk's red armor
2%, then 13 to 16% from the pros' run-ups; bridge to rail 0 of about 2,700; 1 rocket fired in 200 tries. And under it lies a wider
fact: in 2.2e's last update his speed on trips was 317 units a second, 45% of trip time over 320, with 22 to 36 take-offs a minute.
He hops without gaining speed; Aerowalk's jump failed at a take-off of about 340 against the 425 needed. The named jumps are a
symptom of not having learnt to accelerate.

Taken from AlphaStar: the league as the curriculum (the bar is his own earlier saves, so it rises with him and nothing is hand-set
as a target). Different: the contest is a time on a leg, not a game. The progress pay is the standard potential form (it changes how
soon he finds a line, not which line is best).

## The changes, opened together

| # | Change | Size and dial |
|---|---|---|
| 1 | **Race stretches**: a round kind of its own (as 2.2e's drill: not a game). One seat alone on a duel map, from a start spot to a destination; random starting speed (0 to 320) and view (any yaw; pitch from level to straight down) | **20% of his learning frames** (owner), held for the whole run; a live dial for the share |
| 2 | **The legs**: a fixed list a map (about 200) so times compare: half to items, a quarter to any floor spot, a quarter to spots at least 64 units above the start within 400 units across (the "high legs") | made once by the build from the walking map; no leg from the pros' data |
| 3 | **Loadout in a race**: a random stack (health 50 to 200, armor 0 to 150); rockets and plasma with ammunition on half the legs, always on the high legs; no enemy, items not taken | |
| 4 | **Race pay**: at the leg's end, won or lost against a time drawn from his own saves' times on that leg (measured every 10 updates on the whole list). The first ghosts: the scripted walker's time and the start network's own times | the size of a frag's pay for a win, the same negative for a loss |
| 5 | **Progress pay**: each frame, the drop in remaining travel time to the destination (discounted potential form: gamma x after minus before, so going away gives it back and circling earns nothing). In the air the remaining time is read from the floor under him | scaled so a whole leg's progress sums to about the race pay |
| 6 | **Self-damage** costs what damage taken costs in games. A death, lava, or the time limit (twice the walker's time, at least 6 s, at most 25 s) is a lost race | |
| 7 | **Who learns**: only the hands (their value, their legs), as the rail drill. The item picker, the lever, the brain and its forecasts, the win value learn nothing from race frames. **The hands are given no race signal**: they see the destination through the same inputs by which they see an item they are heading to | |
| 8 | **His own times feed the item picker**: the travel time to an item it reads becomes the smaller of the walker's time and his median race time on that leg, refreshed every 10 updates | identical at the start (no race times yet); a live dial 0 to 1, at 1 from the start |
| 9 | **A jump needs a press**: `AUTO_HOP=0` (a jump held over a landing does not jump again) in training, the checks, and written into the export so servers match (owner 10-19: "he shouldnt strafe jump with holding the jump key ... everybody agrees that's wrong") | from update 0; a physics switch, cannot be faded |
| 10 | **The fight network's win pay scale** raised so the win part stays at or above its flat pay (0.96 to 0.99 from update 46 of 2.2e; rule 14) | re-measured on the start's games; the scale = that ratio x 1.15, never under 1 |
| 11 | **The rail drill off** (`RDRILL_P` 0; owner: "keep it off for now"). Rail pickup pay 0 and far-rail pay 0.2 stay. The lever, the pay split, the judge that reads the items, aim4: as 2.2e | |

## Before the start (technical and physics only; behaviour is judged by the run)

- The real game against the simulator: a pressed jump on flat ground, on stairs, at a ledge; the Aerowalk circle jump; bridge to rail;
  a plasma climb (`plugins/rjlab.py` or its like on a private server, nothing training). A mismatch stops the build and goes to
  the owner.
- 2.2e's end played with change 9 alone: trip speed, take-offs, frags and big items a seat-minute, against the same with it off.
  Reported, not a gate.
- Off = bit-identical for changes 1 to 8 by fixed-seed replays; the start answers as 2.2e's end with the race share 0, change 8's
  dial 0 and `AUTO_HOP=1`.
- The gradient check: race frames reach the hands only.
- The progress pay cannot be farmed: a scripted seat that hovers, circles or jumps in place near a ledge earns at most 0 net.
- Settings check against 2.2e's command; live accept; start dry run; two updates at full size (the measured race share of his
  learning frames is 20%).

## Checks and readouts

- Every 10 updates and the end, 200 games against 2.2e's end, both seats aim4 and `AUTO_HOP=0`; every fourth also against 2.1d's
  end. Under 40%: MAJOR, flagged in the chat at once.
- With every check, on the fixed legs, him alone: the median time by map against the walker's; Aerowalk lightning gun to red armor
  made; bridge to rail made; high legs made, by rocket, by plasma, without; health spent a leg.
- In games, every update: speed on trips and the share over 320 and over 400; take-offs a minute; rocket jumps a game and the health
  spent on them; lava and fall damage; lightning gun, rocket and rail hit rates (aim shares the hands).
- Alarms (reported, never a hold): lightning gun or rocket hit rate in a check 5 points under the start's; self-damage in games
  over twice the start's; race pay collected with no leg finished.

## Red team

| Hand-set or assumed | The measured alternative | Watch |
|---|---|---|
| 20% share (owner) | none | hit rates in the checks |
| The leg list and its mix (half, quarter, quarter) | legs drawn by where he loses the most time | maps with few high legs; legs never finished |
| Race pay the size of a frag; self-damage at the game's price | none: together they set how much health a second is worth | a rocket jump on every leg, or on none |
| Progress pay in the air read from the floor under him | landing-only pay (failed five times) | pay collected over a ledge without landing: the farm test before the start |
| The time limit (twice the walker's) | none | the share of legs timed out |
| The median race time as "his time" (change 8) | a learned forecast of his own time | the item picker sending him over a jump he makes half the time; Aerowalk read by itself (v14: 12-88) |
| A ghost drawn from all his saves evenly | the newest only | times that stop falling |
| The pros | not used at all, not even as a readout | |

**Pay pathologies:** the pay in games is 2.2e's with change 10's scale; the build re-runs the frag checks (negative frags, sign
flips, lopsided games) on the start's games. Race pay and progress pay are exactly 0 on every game frame.

**Where self-play leads:** in races, the fastest line he makes reliably, with a rocket jump or a plasma climb only where the time
saved outweighs the health at the game's price. In games nothing new is paid: a jump is taken only where the item picker's shorter
time and the win pay make it worth it; two copies who both rotate faster contest the big items sooner, which is how good duels look.

## Research check

1. **The game**: strafe and circle jumps are the game's air and ground acceleration (MECHANICS 4.2), in the simulator from the
   game's own movement code with the measured `QL_*` fixes; rocket-jump push and damage fitted within a point of the game (4.3); the
   plasma climb is one own measurement of the push (4.3), not yet shown in the simulator: the pre-start check. Auto-hop: MECHANICS
   section 7 and B-269; the plugins set the bot's `cg_autoHop` from the export.
2. **What wins**: reaching the red armor and mega first serves the stack (the first of the owner's three lines; DUEL_STRATEGY
   "Principles distilled"). Health spent on a rocket jump works against it: priced in the race and by the win pay in games.
3. **The player's view**: nothing new is perceived. He knows the map as a player does; his own times are what a player knows of
   his own movement.
4. **In and out of control**: faster rotations serve both; the out-of-control player gains the more (escape, the unwatched way).
   No camping exploit: races pay nothing in games.
5. **Self-play equilibrium**: above.
6. **Bot precedent** (filled by the build, 2026-11-23): `docs/research/BOTS.md` section 6 (Sony GT Sophy): its time trial is the
   closest precedent, a lap against the clock learnt by RL, with all its training scenarios present at once in every batch (no
   sequential curriculum), which is how the races sit beside the games here (a fixed 20% share). Section 7.3 (Ubisoft La Forge, RL
   navigation): an agent given only a goal and its own senses learnt movement a navigation mesh cannot express (jumps, ledges), over
   90% of scenarios; it used a widening spawn radius, which 2.3a does not (legs are drawn from the whole map at once). Section 8.1
   (the Quake III bot's AAS): rocket jumps as hand-built "reachabilities", the opposite of this card (nothing named or dealt). What
   failed is ours, not the notes': `docs/HISTORY.md`'s jump runs and rocket-jump runs (paid only on landing; the card's "Why races").
   The notes do not cover ghost races against one's own earlier times (AlphaStar's league is the nearest, section 5).
7. **Rule 12** (filled by the build): no pro outcome is a target. The legs come from the walking map (`tools/run/race_legs.py`), the
   ghosts are his own saves' times and the walker's, the pay is his own progress and the race against those. Two READOUT legs are
   measured with each check and never raced in training: Aerowalk's lightning gun to red armor (the items' places) and Campgrounds'
   bridge to rail, whose start is the walking-map point nearest the gap's take-off in `sim/pro_gaps/campgrounds.json` id 9 (a fact of
   the map's geometry, used only to place a readout); "made" there is a measurement, never paid.

## Principles (docs/design/PRINCIPLES.md)

Follows 1 (a time trial is how a player learns movement), 8 (the hands are paid for the hands' job), 9. Follows 6 for changes 1 to
8. **Breaks 6 once**: change 9 is a physics switch and is not identical at the start; its cost at update 0 is measured before the
start. Principle 3 (the hands practise before the chooser is judged on it) in the drill form that 2.2e showed safe, not as dealt
practice in games.

## What it rests on, and what would make it fail

It rests on the progress pay making a first accidental rocket jump pay, and on his own times moving the item picker. It fails if he
never fires down while jumping (the next step then: high legs started at the foot of the ledge, looking down); if the progress pay
in the air can be farmed; if pressing every jump under 8 key changes a second costs more than it gains; if the hands cannot see a
race destination as they see a game target (the build reads this in the code: a real fork goes to the owner).

## Not verified at the time of writing

How the hands see a destination that is not an item; whether a plasma climb works in the simulator; the cost of change 9 at update
0; whether 20% of learning frames in races holds his aim (2.2e was level at 6%).

## Decided from the design's intent (recorded; the owner can overrule)

The leg mix; the stack and loadout draws; the time limit; the 1.15 margin of change 10; the alarms' sizes; ghosts drawn evenly from
his saves; checks every 10 updates.
