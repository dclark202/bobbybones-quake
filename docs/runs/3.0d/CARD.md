# 3.0d: he can choose to fight, and his aim reads his keys (card)

**Status: its forks decided by the owner on 2026-12-07 (the last section; W-052). Not built, not started.** Written for the owner and for a second agent's review.
What the owner has decided is marked **decided**; everything else is **proposed**. The files beside this card:

**Revised 2026-12-07 after the second agent's review (`GEMINI_REVIEW.md`; its findings checked in code by the design session,
`EVIDENCE.md` 7).** What changed: F is replaced (the big-order pay is weapon pay and stays; the part that chooses his target is
paid for fights from now on); A1 no longer ends the hunt when the enemy comes into view; the four "what each key would do" inputs are cut; B's build notes; two readouts added.

| File | Holds |
|---|---|
| `DETAILS.md` | Each change exactly: definitions, numbers, the order inside a frame, what the learner scores |
| `EVIDENCE.md` | Every number this card rests on, where it was read, and what was not read |
| `REVIEW.md` | For the reviewer: the claims most worth attacking, the open forks, how to check each |
| `GEMINI_REVIEW.md` | The second agent's review, as received |
| `dice_model.py` | The model of the hand behind the dice's numbers; runs in a minute |
| `../../design/FIGHT_PLAN.md` | The fault as a whole and the plan after the meld |

## The owner's page

| | |
|---|---|
| **What it is** | 3.0c's network, from 3.0c's end, trained in this repository on the trainer carried here (`WORKLOG.csv` W-045). A short to medium run. It also shows the new trainer works before the meld (owner, 12-07) |
| **Why** | 3.0c's end collects items and fights when it meets the enemy; it almost never chooses to. His target is "the enemy" 3.6% of the time, and that target walks him to an item. His aim hits (lightning 42%) but shakes (the view changes speed by 1.23 degrees a frame; 2.4i 0.61; people 0.4-0.5). Body, aim and fire are rolled apart. If the meld copies this, the new network starts as a collector (owner, 12-07, W-049) |
| **The aim of the run** | A teacher for the meld that goes to the enemy when it pays, fights with its own legs, aims with body and mouse together, and whose aim is learning to be decided |
| **Its end** | Replaces 3.0c's end as the meld's teacher (**decided**, W-046) |
| **Not in it** | The new head, the critic that sees the truth, the new shape: the meld's. The judge's exit and the league: after the meld |

## Every change from 3.0c

### A. He can choose to fight, and nothing takes the fight from him (proposed; `FIGHT_PLAN.md` N1, N2, N5)

| # | Today (3.0c) | 3.0d | Why |
|---|---|---|---|
| A1 | The target "the enemy" leads to the item or holding place nearest the enemy's believed place; the fight options' points (from the pros' games) can stand in for it | It leads to where the brain believes the enemy is (his seen place while seen). The game gets ways between any two points of a map | Choosing the enemy is useless today (3.6% of his time; 4.9% when ahead on stack). 3.1's enemy row needs the same ways. The ways are made from the game's full route graph (teleporters, jump pads, the open jumps), not the walking-only table; the maps have 849 to 1,827 standing points, so the tables are small. **And the hunt no longer ends when the enemy comes into view** (today `note_hunt` marks it done on sight, which ends the trip and draws his target anew at the start of the fight): it ends when the enemy dies or nothing is believed of him |
| A2 | The movement network bolted to the hands adds into his memory and onto his key and turn scores on every frame with a way | **Unchanged** (decision 6): it stays exactly as in 3.0c. Nothing switches or fades it | The owner: a hard override of his movement is forbidden; an additive score, always present, is what stays until the meld |
| A3 | Eight of his 17 targets are the pros' holding places (12.4% of his time) | They leave the list: their scores are taken out before the draw, so his odds over the other targets keep their ratios | Rule 13; the meld has no such rows, so the teacher's time on them cannot be taught |

### B. The movement-and-aim part, added beside the hands (decided, owner 12-07, W-058; `DETAILS.md` 2)

3.0c's hands are one network whose one output layer gives every score (keys, turn, pitch, fire); there is no aim network to
replace, and his aim lives in that layer. So the part **adds** to those scores. It is bolted on, always present, has a cost on
the size of what it adds, and goes away at the meld, where the new hands are built with aim reading the body from the start.

| # | Today | 3.0d |
|---|---|---|
| B1 | Forward/back, strafe and jump/crouch are three separate rolls from the hands' scores (plus the movement network's add) | The same three rolls. The part adds to their scores, read from the hands' memory |
| B2 | Turn and pitch are rolled without knowing this frame's keys | The part adds to the turn's 61 and the pitch's 35 scores, reading the hands' memory **and the keys that will play** this frame (after the fingers' 100 ms holds, by the game's own rule) |
| B3 | Fire is rolled without knowing this frame's keys or aim | The part adds to the fire score, reading the keys that will play and the turn and pitch steps just drawn |

Its last layers start at zero, so update 0 plays exactly as 3.0c's end. The cost on its adds' size starts at the weight the item
picker's add carries (0.01). No single 27-way body output in 3.0d: that is for the new network.

### C. What he is told (proposed; `DETAILS.md` 3)

| # | Input | Count |
|---|---|---|
| C1 | The enemy's slide across his view, left-right and up-down, each split into the part from the enemy's motion (as old as his reaction time) and the part from his own (now) | 4 |
| C2 | His sideways and closing speed against the line to the enemy; the time until he lands | 3 |
| C3 | **Hearing: coming or going**, live (always 0 today): the change in distance to the sound's source since the last sound from the same player, with an error of 80 units a second and a "no trend yet" flag (the design of W-042). **Decided**; the owner calls it the biggest fix | 1 + flag |

All start at zero weight; their averages and spreads are measured on 3.0c's end before the start.

### D. The aim's dice get a memory (owner: "I like the idea of this aim config"; the numbers are proposed; `DETAILS.md` 1)

| | Today | 3.0d |
|---|---|---|
| D1 | Turn and pitch are a fresh roll from his odds every 25 ms | Each has a lean that drifts: each frame it keeps 82% of its last value. His odds are laid side by side from the leftmost step to the rightmost and the lean picks the place; the step there plays. When his odds move, the step moves the same frame |
| D2 | | The memory is the hand's own lag, 127 ms (87 + 40, from `aim_1.0`'s two filters), a per-player setting saved with the network. From 0 at update 0 to 127 ms at update 25 |
| D3 | Three draw functions (trainer, checks, server) | One |

The hand (`aim_1.0`), the eyes and the keys' holds do not change.

### E. Fixes (decided, W-046; `DETAILS.md` 5)

The seven "ways" inputs and the gauntlet ammo input deleted (always 0). "Made a noise near a believed enemy" and "enemy has the
mega / red armor" fixed if W-039's tests confirm the faults. Misnamed inputs renamed, dead code in `step` deleted. The 54 inputs
with unmeasured averages measured. Every network under its own saved settings in every seat. The two-maps-in-one-process fault
checked in the trainer.

### F. The part that chooses his target is paid for fights (proposed; found by the review, checked in code)

| Today | 3.0d |
|---|---|
| His target's scores get all of their learning from the item picker's own pay (the hands' share of that gradient is set to nothing), and that pay is **the item pay plus the judge's win pay**. Damage dealt and taken, frags and deaths (43% of his pay by size) never reach the part that chooses where he goes; fights reach it only through the judge | The item picker's pay is his whole pay: items, fights and the win pay. The trainer already has the dial for it (`H2_CPAY`); from 0 at update 0 to 1 at update 10, so its value output can follow. The item picker is not held still for the run's first updates (`h2_choice_warm` 0: it is not a new part) |

The pay itself is 3.0c's, unchanged. The pay booked as `big_order` stays: it pays the first, second and third big **weapon** of a
life, not an item round (the first draft misread it). The judge stays through 3.1 (decided 12-05).

### G. The run's machinery

The carried trainer (W-045); values that change during the run in the run's own schedule file; the pinned interpreter (Python
3.12.7, numpy 2.0.2, scipy 1.13.1); `tools/run/reaper.py` in the start script; rule 21's comparisons played at the end
unasked.

## Stages

| Updates | What moves |
|---|---|
| 0 | A1 (the enemy's way), A3 (holding places out), B and C in at zero weight, hearing live, E |
| 0 to 10 | F: the fight pay into the item picker's pay, 0 to 1 |
| 0 to 25, straight line | The dice's memory 0 to 127 ms |
| 25 to the end | Everything held |

The length is the owner's. Nothing holds or steps back on its own.

## Checks

200 games every 20 updates on the ten maps against **3.0c's end under its own saved settings** (fresh dice, its own targets and
movement network): the start is the control. At the end, unasked: 3.0d's end in 3.0c's own
game, and each seat under its own hand.

## Read at every check, both seats, beside the record

| Readout | For scale (not a target) |
|---|---|
| Share of time his target is the enemy: in all, in contact, when ahead on stack | 3.0c: 3.6%; 5.7% of his target changes in contact; 4.9% |
| Frags within 10 s of a contact that began with the enemy as his target; fights begun ahead against behind | New |
| Out-stacked: he dies; the weaker side hits first | 3.0c 0.42 (pros 0.30); 0.33 (pros 0.47) |
| On the target "the enemy": the item picker's score, the fight lever's, the slow plan's pull | 3.0c: item scores' size 19.5, lever 0.45; the pull at a 3.6% share is 2 x log(0.036) = -6.65 |
| In contact: share of time he moves sideways with the enemy; the whole slide against the enemy's part; frames his view takes to answer his own strafe | New |
| Hit rate and the view's change of speed in the air and crouched against standing | New |
| Lightning, machine gun and rocket hit rates; lightning shots a minute | 3.0c 42% / 37% / 47%; 144 |
| The view's change of speed, typical and large; share of view speed the enemy's motion explains | 3.0c 1.23 / 4.27; 0.36. 2.4i 0.61 / 2.2; 0.55. People 0.4-0.5 / 1.4-1.9 |
| The spread of his turn odds; weight on both sides; most likely step the fastest; the spread on the 4 frames before a rocket | 3.0c 4.65 degrees a frame; 3.0b 39%; 3.0c 29%; new |
| Does he steer against his own lean: how his odds' average next frame goes with this frame's lean | New. Clearly negative (under -0.15): he is cancelling the dice, not narrowing |
| The size of what the part adds to the keys, the aim and fire; the size of the new inputs' weights | Zero at update 0 |
| The movement network's add in contact, beside the part's | Read only; nothing switches it |
| Mega and red armor shares, speed, key changes refused, empty weapon in hand | 3.0c 52% / 39%, 309, 36%, 1.35% |

**Shown wrong, reported at once, at update 40:**
- his share on the enemy when ahead has not at least doubled (4.9%);
- the record against 3.0c's end under 40% (rule 18), or lightning shots a minute falling as in 3.0b (180 to 38);
- lightning under 30% or rockets under 45%;
- the spread of his turn odds still above 4; or under 2 with the view still changing speed by more than 1 (then the shake is
  the hand being overdriven with full-speed steps, not the dice: the hand is the next thing to look at, on the owner's word);
- his share on the enemy stuck while the item picker's score for it rises: the slow plan's pull is holding it down;
- the new weights still near zero.

## Set by hand or assumed, and what would show it wrong

| Part | Assumed | Shown wrong by |
|---|---|---|
| He does not choose the enemy because the choice is useless and his legs are not his in a fight | His numbers (`EVIDENCE.md` 1) and the code's path | A1 and F in and his share on the enemy does not move |
| His score for "the enemy" can rise in a short run | With F the part that owns the target's learning is paid for fights for the first time. The slow plan's pull (twice the log of its forecast of his own target odds) stands at -6.65 on a 3.6% target and follows only as his odds move | The share flat at update 40 with the item picker's score for it rising: the pull is the block |
| A lean that lasts as long as the hand's lag makes wide, two-sided odds cost hits | `dice_model.py`: at a spread of 4.65 the wobble of the view's speed goes from 1.44 (fresh) to 3.40 degrees a frame (127 ms) | The spread not falling while his hit rate does |
| Narrow odds are the cure for the shake | The same model: spread 2.0 gives 0.23-0.27 typical, 1.0 gives 0.11-0.14, under any dice | A narrow spread with the view still changing speed by more than 1 |
| 127 ms | The hand's lag at rest; the second filter is faster at speed | A check at 60 ms and at 250 ms after the run |
| Weights that start at zero get learnt | 3.0c's finger inputs started so and moved key refusals only from 39% to 36% in 145 updates | Their sizes at update 40 |
| 25 updates of ramp | 3.0a's, 3.0b's, 3.0c's | A dip at update 20 is expected and reported, not acted on |
| The learner may credit a turn step as a fresh draw from that frame's odds | True of each step alone; with a lean the frames are linked | The learner's odds against the played ones off by more than 1e-3; the aim not learning |

## Weaknesses, unasked

- **It is a lot at once**: a new trainer, the fixes, A to F. They open together on the owner's word that the fault is systemic.
  The readouts tell them apart; the record alone does not.
- **His lightning will get worse before it gets better.** 3.0c's end plays wide, two-sided turn odds that the hand hides under
  fresh dice. The ramp spreads the cost. 3.0b gave up the lightning gun under a hand that hurt it.
- **The first checks dip** for A3 as well: it changes his play from update 0.
- **Where to go is still a sum of parts trained apart** (the hands' scores, the item picker, the slow plan, the fight lever), and
  the kept random numbers still hold his target. 3.0d makes the enemy worth choosing; it does not rebuild the chooser. The meld does.
- **The judge still pays for stack at pickup** through 3.1.
- **Two collectors do not punish each other in self-play.** 3.0d gives him the means to hunt; whether hunting wins depends on
  opponents that make collecting lose, and those come after the meld.
- **The part reads one frame deep.** A strafe he will start next frame is not known to this frame's aim.
- **The movement network still adds in a fight.** With "the enemy" now leading to the enemy, its add pulls toward walking at
  him when he is the target. It only adds to scores; the hands and the part can outweigh it. Its size in contact is read.
- **A cost on size slows a part that starts at zero**, and the aim's answer to a strafe is not small (0.9 to 1.5 degrees a frame).
- **Narrow odds may not end the shake.** Over half of it may be full-speed steps flipped left and right to drive the hand's
  inertia faster (most likely step the fastest on 29% of frames). The dice do nothing against that. The hand is decided
  (`aim_1.0`) and is not reopened here; the readouts say if it has to be.
- **He may learn to cancel the lean** by shifting his odds against it, since he sees his own view at once. The view would
  still smooth; the spread readout would not show it. Hence the new readout.
- **Read since the first draft** (the review's findings, checked): the item picker's pay, the big-order pay, `note_hunt`, the
  finger rule's shared little finger. **Still not read by the design session:** the judge's item term (the review says it pays
  for being nearer the mega and red armor than the enemy), the slow plan's training, the fight options (the review: dead in 3.0c).

## Research check

1. **The game.** No rule of the game changes. A1 uses the game's own ways.
2. **What wins.** A duel is won by frags; control of items is a means to uneven fights (`CLAUDE.md` rule 16). A player ahead on
   stack who does not go to the enemy does not turn the stack into frags.
3. **The player's view.** A person mirrors the enemy's strafe so the mouse has less to do (the owner, 12-07); a person knows what
   his own keys will do to his view. The slide is worth 0.92 degrees a frame at 320 units a second and 500 units.
4. **In and out of control.** A1 gives the player in control the hunt; nothing here teaches the player out of control to hide.
5. **Self-play equilibrium.** No pay changes. What changes is which part learns from the fight pay. See the weakness on two
   collectors.
6. **Bot precedent.** AlphaStar and OpenAI Five choose the parts of one action in order, each read with the ones before, and draw
   no strategy label by dice (`docs/design/STRATEGY_PLAN.md`). Noise that is linked over time is used for the same kind of
   learner on real robots to stop shaking (Raffin et al. 2021; Eberhard et al. 2023; Hollenstein et al. 2024): cited from memory,
   not re-read for this card.
7. **Rule 13.** People's recordings set no target here. A3 removes the pros' spots from his choices. The pros' data that still
   reaches other inputs is left for the new network (`WORKLOG.csv` W-040).
8. **Rule 14.** Nothing is dealt and nothing holds him to an action: D changes how his own odds are drawn; the part of B only adds to
   his scores, starts at zero and is learnt by pay; C starts at zero.

## Before the start

1. **Off = identical:** memory 0, the new weights at zero, the dials at their start, A1, A3 and hearing switched to 3.0c's: a replay
   equal to 3.0c's end action for action. And the trainer's own proof (W-045): two updates from 3.0c's end equal the first
   repository's.
2. The dice are honest: on fixed odds, a million steps come out in the odds' own shares at memory 0 and 127.
3. The keys the draw says will play are the keys the game then plays, on every frame of a recorded game.
4. A test for each new name (rule 8): each input against its definition; "the enemy" leads to the believed place; the movement
   network's add is what it was in 3.0c, frame for frame.
5. The learner's odds for the keys, aim and fire, recomputed from what was stored, equal the odds drawn from; the cost on the
   part's size reaches the part and nothing else.
6. The start script's dry run; two updates at full size.
7. A check of the start save against 3.0c's end gives about 50%.

## The owner's decisions so far

- 3.0d trains here on the carried trainer and is its proof (W-044, W-046).
- The fixes of section E; "coming or going" live is the biggest (W-046).
- 3.0d's end is the meld's teacher (W-046).
- Movement and aim are decided together, jump and crouch included, fire as well; built whatever a measurement says (W-048, W-049).
- "The enemy" takes him to the enemy's believed place; the movement network does not overwrite him in a fight (W-049).
- The aim's dice with a memory: liked; the exact numbers not yet answered.

## The owner's decisions on the forks (12-07, `WORKLOG.csv` W-052). Where the text above differs, this wins.

1. **The dice's memory: 127 ms, ramped over updates 0 to 25** ("agree").
2. **The holding places leave his target list now** ("out now").
3. **The item picker is paid his whole pay, fights included** ("yes"): 0 to 1 over updates 0 to 10.
4. **The control for the checks is 3.0c's end under its own settings** ("yes"). No check against 2.2e's end: owner 12-07, "I don't need a fourth check against 2.2e, checks against 3.0c only" (W-063).
5. **Length: "100 / 12 hrs"**: 100 updates, 12 hours at the most (3.0c made 146 updates in 15 hours 43 minutes).

6. **The movement network stays exactly as in 3.0c** (owner 12-07, W-057: "keep 3.0c as is, and simply add on this
   movement+aim part"). It adds to his scores on every frame with a way, as it does today; nothing switches it off, in a fight
   or out of one, and nothing fades it. **A2 is withdrawn in every form** (zero while he sees the enemy; the fade back; zero
   everywhere). A hard override of his movement is forbidden; what touches his movement from beside the network is an additive
   score, always present, with a cost on its size, bolted on, and gone at the meld. The readout of the movement network's add
   in contact stays, as a readout only.
7. **The movement-and-aim part is the bolted-on, additive one** (owner 12-07, W-058: "Ok that seems right to me"): section B as
   written above. Three separate key rolls stay; the part adds to the keys', the aim's and fire's scores with a cost on its
   size; the aim's add reads the keys that will play. Shown wrong at update 40 by its adds still near zero (the cost too heavy)
   or larger than the movement network's alarm size of 40 (too light).

8. **3.0d's part is the simple patch; the meld gets the full design** (owner 12-07, W-058): "The meld network *must* be the
   principled one with the right aim+movement+fire cross references."

## Corrections from the build's first stage (12-07, `WORKLOG.csv` W-059; the worker's reading, its deciding lines checked)

- **F's dial has to be put back.** The carried trainer has no `H2_CPAY` dial: the carry folded it out because 3.0c ran with it
  off (`trainer30.py` 4612 is the constant 0.0). F becomes a new trainer setting, `h2_cpay`, scheduled 0 to 1 over updates 0 to
  10. The item picker's own value output follows the larger pay; no extra value part is added (the first repository added one).
- **Seeing the enemy does not redraw his target's random numbers** (the card and the review said it did): the trainer's "trip
  ended" leaves arrivals out (`trainer30.py` 135). What sight does do: it marks the hunt done, which frees his choice and forces
  a reading at once and stops the way's pay. The fix stands as written: sight marks the arrival only.
- **Test 1 cannot be "action for action" for turn and pitch.** At memory 0 the new draw is still a fresh roll from the same
  odds, but it uses the random numbers differently from the old draw, and the keys are now drawn before the aim. What is proven
  instead: on a replay fed 3.0c's recorded actions the odds of every output are equal frame for frame, and the dice's shares
  equal the odds (`DEVIATIONS.md` row 2).
- **Taking the slow plan's forecast over the nine kept targets changes nothing** (it adds the same number to every kept
  target); only masking the eight holding places' scores matters. That line of A3 is dropped.
- **The dice's memory is scheduled by the trainer** during the run and written into the save's per-player block at the end,
  because the run's schedules move trainer settings only.
- **The ways are made twice per map:** on the field his seats' ways come from, and on the movement network's own field, since
  its way to the enemy needs its own graph.
- **Checked true by reading:** the fight options are never chosen in 3.0c (nothing asserts it; an assert is added); the judge's
  item term pays for being nearer the mega and the red armor than the enemy, and measures that on walking ways without the open
  jumps; `h2_choice_warm` would hold the item picker for updates 0 to 10 unless 3.0c's 146-line record is in the run folder, so
  it is set to 0; the maps have 849 to 1,827 standing points.

## The owner's answers of 12-07, afternoon (W-060)

- **The first test as changed is accepted** ("yes"): with every change off, the odds equal 3.0c's end frame for frame and the
  draw's shares equal the odds (`DEVIATIONS.md` row 2, closed).
- **3.0c's end is copied into this repository as 3.0d's start save** ("yes"): the save, its optimiser, its record and its
  opponents, under `data/runs/`. The first repository is not changed.

## The fault tests' verdicts (12-07, W-039's tests on branch `carry-teacher`, commit cfcf23e; the carry session's report, not re-run here)

- **"Made a noise near a believed enemy": a true fault.** It tests against the enemy's true place of the frame before (25 ms
  old), not the place as old as his reaction time. Fixed in 3.0d: the delayed place.
- **"Enemy has the mega / red armor": a true fault.** Set by hearing only: a pickup seen beyond earshot leaves it 0 while the
  count of his pickups already counts it. Fixed in 3.0d: seen or heard.
- **The seven "ways" inputs, hearing's "coming or going", the gauntlet's ammo: constant 0, confirmed.** As decided: the ways and
  the gauntlet deleted, coming or going made live.
- **"Damage he dealt includes his own splash": false.** Only three input names were wrong; they are renamed. No game fix.
- The carried teacher against 2.2e's end gives 3.0c's last check exactly (177-23, every one of 28,616 numbers equal).

Not built. The build waits for the carried trainer's proof (W-045) and the owner's word.
