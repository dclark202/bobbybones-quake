# The game (the simulator, its settings, its pay)

**Status: proposed, for the owner's approval. Nothing here is built.** Written 2026-12-05 from the owner's decisions of that day
(`docs/BRIEF_3.1.md`) and from the inventory of what run 3.0b switches on (`WORKLOG.csv` W-016; `data/reads/game_inventory.md`,
`game_switches_30b.csv`, `inputs_30a_by_group.csv`). The inventory was made by workers; where a line below rests on a worker's
finding that the planning session has not read in code itself, it says "(worker)".

**Superseded in part, 2026-12-06 (`WORKLOG.csv` W-035). Where the text below differs, this wins.**

- **The game is 3.0c's, not 3.0b's** (`docs/runs/3.0c/CARD.md`): the hand is `aim_1.0`, the fire finger holds 100 ms, he has
  the finger inputs, the two truth repairs are made, the brain's lesson is truth only. Sections 3.3 and 3.4 read accordingly.
- **How it is carried over** is `CARRY_PLAN.md` (branch `carry`, W-032, W-033); section 4 below is history.
- **The student's inputs** (3.7) are named and grouped, declared once, and designed on the network's pages (W-034). The group
  table in 3.7 stands as the list of what the teacher has.
- **Forks answered by the owner:** 1, rounds are 75% whole games and 25% pro starts (W-026; rule 13 now allows a round to start
  from a recorded moment). 2, the fire finger is 100 ms. 3, the pay is left as it is until the one change after 3.1. 5, the
  jumps stay, the pros' paths and times are dropped. 6, the two absent maps stay out. 7, the map-cell code is kept ("this is
  map knowledge, a crucial part of the game").
- **Still open:** fork 4 (weapon keys outside the 64-a-second budget; recommended: leave).

## 1. What is decided

- 3.1 plays the teacher's game: 3.0b's physics, senses, hand, keys, maps and pay, as they stand after its ramp (update 25 on).
- One settings file is the game. Training, the checks and the server read it. Nothing switched off is kept. One code path for the
  simulator and the server. Every saved network carries its per-player settings.
- The game is carried over from the first repository by cuts, each proven by a fixed-seed replay.
- The pros' holding places and every input made from the pros' choices are dropped.

## 2. Where it starts from

The simulator that 3.0b trains in is `sim/duel_env_ffa.py` (21,135 lines) through a 55-line wrapper, not `sim/duel_env.py`. The
two are near copies, about 430 lines apart, kept in step by hand. **This repository carries one file, the one that trains.**

| What exists in the first repository | What 3.0b uses |
|---|---|
| 387 Python files under `sim`, `plugins`, `tools` (248,000 lines) | At most 77 (85,000 lines) |
| 515 switches read by the simulator | 121 on, 162 off, 232 numbers (109 of them never set) |
| 1,195 input columns | 898 in the teacher's list, 43 of them constant |
| About 40 pay names | 14 that pay; 26 at zero, several still computed every frame |
| Round kinds: games, pro starts, fight starts, plain rounds, arenas, item runs, jump runs, drills, races | Games, pro starts, fight starts |

## 3. What the game becomes here (proposed)

**3.1 Three zones.**

| Zone | Holds | Comes from |
|---|---|---|
| `game/` | Physics, items, weapons, sounds, sight, the hand, the keys, the clock and score, routes, the pay, the student's inputs | The old simulator, cut down |
| `teacher/` | Everything only the teacher needs: its input list, its target and trip rules, its movement branch's map table, the pros' holding places and place numbers, its networks | The old simulator's parts, moved as they are and never edited; deleted with the teacher |
| `play/` | The server side: it calls `game/`'s own functions with the real game's state | Written new |

**3.2 Settings.** A switch that is on in 3.0b becomes plain code with no switch. A switch that is off is deleted with its code. A
number that plays becomes a line of the settings file, with its unit and what it does. The values taken are 3.0b's after its
ramp; the ramp's start values and the old chain they blend from are not carried.

Two kinds of line, kept apart in the file: **the game** (the same for everyone: maps, items, weapons, round length) and **the
player** (the hand, the eyes, the keys). A saved network carries the second kind and plays with it in any seat, so the simulator
holds the player's settings per seat, not per process as today.

**3.3 The hand, eyes and keys, as 3.0b ends.** aim7: the turn command averaged over 100 ms, then two stages at 8 Hz; turn cap
1,200 degrees a second; hand noise 8% of the speed plus a little; the mouse pad 600 degrees. Eyes: reaction 100 ms, notice 175 ms,
a sight error that grows with the enemy's apparent size. Keys read every 25 ms; each left-hand finger held 100 ms after it acts;
64 key actions a second; the weapon keys on a 100 ms hold of their own. Zoom does not exist.

**3.4 Rounds.** Whole ten-minute games with overtime, both players spawning as in a real duel. (Fork 1.)

**3.5 Maps.** The ten training maps. Each needs, from the map alone: the map file, the walking map, the zones. (Forks 5 and 6.)

**3.6 The pay in 3.1: 3.0b's, each named for what it pays.**

| Pay | Size |
|---|---|
| Frag / death | +1 / -1 |
| Damage dealt / taken | 0.005 a point / 0.9 x that |
| The judge: the change in his chance of winning as the judge reads it, and the result at the game's end | 0.33 x a scale; about half of all pay by size |
| Health and armor picked up, by the point | 0.004 a point up to 100, 0.002 above, zero-sum between the two players; what decays above 100 is charged back |
| The big three weapons, by the order he gets them in a life | 0.10, 0.06, 0.05, zero-sum |
| A rail hit from far | 0.2, from 500 to 800 units |
| A dropped weapon picked up | As the big three |
| **Living without a big weapon** | A cost of up to 0.25 a minute |

The last line is in 3.0b's command and in no card or list of its pays. It is carried only because 3.1 keeps the teacher's pay;
it is yours to keep or drop (fork 3).

Not carried, because they pay nothing: the flat amounts for mega, red and yellow (never reached: the per-point pay takes every
pickup first, and the ledger had been naming the per-point pay after them), and the 26 terms at zero.

**3.7 The student's inputs.** The teacher's 898 columns are not carried as the student's list. Group by group:

| Teacher's groups | Columns | For the student |
|---|---|---|
| Himself, walls, floor, sight, hazards, own hands, his movement | 86 | Kept |
| The enemy as seen, enemy shots, pain, hits, sounds, hearing, lead, grenade arc, rocket aim, dodge, the new sight and cover rays | 232 | Kept, with two repairs: his own rockets are given only when in his view, and the dodge inputs use the enemy as he sees him. Both read the truth today |
| Weapons, items, more items, small items, dropped weapon, clock and score, time since each item taken, what he remembers of pickups and deaths | 252 | Kept; the items become rows (one per pad) |
| Place: his position, teleporters, jump pads, spawn points | 29 | Kept |
| The pros' numbers for his cell, the pros' eight places, the eight holding places | 135 | **Dropped** (rule 13) |
| The hand-made belief of where the enemy is, and the brain's forecast passed in as columns | 31 | **Replaced** by the brain's beliefs given directly |
| His target, the lever's columns, the ways | 43 | **Replaced** by the goal as the head picks it: what it is, and the route to it |
| Columns that never change (heavy machine gun, zoom, "owns machine gun") | 43 in all, across groups | **Dropped** |
| A learnt 16-number code for his map cell and the enemy's | 32 | Fork 7 |
| Routes: seconds to each big item; the next jump on his way | 12 | Kept, subject to fork 5 |

Every input the student keeps gets its average and spread measured before the start, and a test that it holds what its name says.

## 4. How it is carried over (decided in outline; the order is proposed)

1. Copy `duel_env_ffa.py` and what it loads, set to 3.0b's values after the ramp. Record fixed-seed games with the teacher
   playing: this is the reference every cut is checked against.
2. Cut what is off, one area at a time (round kinds never drawn; free-for-all; the old hand chain; the 162 off switches; the
   zero pays). After each cut the reference games replay identically.
3. Turn what is on into plain code; move the numbers into the settings file. Identical replay again.
4. Move the teacher-only parts into `teacher/`. Test: the teacher gives the same odds on the reference games as in the first
   repository.
5. Make the player's settings per seat. Test: two seats with different hands each play their own.
6. Add the student's inputs, the per-pad rows and the route to the enemy's believed position, as new code beside the teacher's.
7. The changes that are meant to differ from the reference (the two truth repairs, the rounds if fork 1 is yes) go in last, one
   at a time, each named as the intended difference.

## 5. Set by hand or assumed, and what would show it wrong

| Part | Assumed | Shown wrong by |
|---|---|---|
| The values after the ramp are the game | 3.0b plays them from update 25 to its end | A setting the teacher's save carries that differs from the settings file (a test compares them) |
| The teacher-only parts can be separated from the game | The old input code only reads the game's state | A cut in step 2 or 3 that changes the teacher's odds in step 4's test |
| Whole games only | Positions the pros got into arise in his own games | Checks lost from behind far more often than level games |

## 6. What the read found that the owner should know

- **The play server differs from the simulator in 13 places today** (worker), among them: a reload jitter on rail and rockets
  that training does not have; his network and the item clocks standing still while he is dead; the enemy's held trigger heard as
  a shot every frame; pain heard through walls; his own splash and falls read as the enemy's hits. They explain part of why he
  plays differently on a server. Here they cannot exist: the server calls the game's own code.
- **The two held-out maps cannot be played in the simulator**: House of Decay and Dismemberment have no map file and no walking
  map there. "Held out" has meant "absent".
- **The fire finger holds 175 ms**, where every other finger holds 100 ms.
- **Weapon-key presses do not count against the 64 key actions a second** since they got their own hold.
- **His eyes read the enemy's speed and distance late but exactly.** This follows from aim6's seven numbers as the owner set
  them; stated so it is not a surprise later.
- **The round mix plays 51% games and 49% pro and fight starts, against 65 / 35 asked.** The cause is not found. It dies with
  the starts if fork 1 is yes.

## 7. Forks for the owner

1. **Whole games only**, or keep rounds that begin from the pros' recorded moments (49% of 3.0b's time; against rule 13).
   Recommended: whole games only.
2. **The fire finger: 175 ms or 100 ms.** No recommendation without knowing which was meant; 3.1 keeps 175 unless you say.
3. **The cost for living without a big weapon** (0.25 a minute): keep in 3.1 as the teacher's pay, or drop now. Recommended:
   keep in 3.1 and drop it with the judge, in the one pay change after.
4. **Weapon keys outside the 64-a-second budget**: leave, or count them. Recommended: leave; they have their own hold.
5. **The pros' recordings in the routes.** Which jumps exist on a map, the pros' ways added to the routes to the big items, and
   the "next jump on his way" inputs are built from the pros' recordings. Recommended: in 3.1 keep the jumps (a measured limit of
   what a person can jump) and drop the pros' ways and times. After the meld, find the jumps with the simulator's own physics
   so no recording is needed.
6. **The held-out maps:** bring House of Decay and Dismemberment into the simulator (a map build each), or stop calling them
   held out. Recommended: build them, after the meld's code.
7. **The learnt code for a map cell** (32 columns from a small network trained apart on map facts). Recommended: drop; his
   position and the sight rays are inputs already, and a part trained apart is what the meld removes.
