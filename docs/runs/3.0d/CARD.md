# 3.0d: he fights by choice, with body, aim and fire as one (card, draft for review)

**Status: draft, 2026-12-07. Not decided, not built, not started.** Written for the owner and for a second agent's review.
What the owner has decided is marked **decided**; everything else is **proposed**. The files beside this card:

| File | Holds |
|---|---|
| `DETAILS.md` | Each change exactly: definitions, numbers, the order inside a frame, what the learner scores |
| `EVIDENCE.md` | Every number this card rests on, where it was read, and what was not read |
| `REVIEW.md` | For the reviewer: the claims most worth attacking, the open forks, how to check each |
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
| A1 | The target "the enemy" leads to the item or holding place nearest the enemy's believed place; the fight options' points (from the pros' games) can stand in for it | It leads to where the brain believes the enemy is (his seen place while seen). The game gets ways between any two points of a map | Choosing the enemy is useless today, so he does not (3.6% of his time; 4.9% when ahead on stack). 3.1's enemy row needs the same ways |
| A2 | The movement network bolted to the hands adds into his memory and onto his key and turn scores on every frame with a way, in sight of the enemy too | In contact (the enemy seen in the last 2 seconds, the game's own `CONTACT_S`) all three of its adds are multiplied by a dial: 1 at update 0, 0 at update 25. Out of contact it walks his way as before, the way to the enemy included | In a fight a route-walker pushes his legs and his mouse toward a place. After A1 it carries him to the fight and lets go |
| A3 | Eight of his 17 targets are the pros' holding places (12.4% of his time) | They leave the list: their scores are taken out before the draw, so his odds over the other targets keep their ratios | Rule 13; the meld has no such rows, so the teacher's time on them cannot be taught |

### B. Body, aim and fire are one choice (owner's decision W-048, W-049; the form is proposed; `DETAILS.md` 2)

| # | Today | 3.0d |
|---|---|---|
| B1 | Forward/back, strafe and jump/crouch are three separate rolls | **Body:** one output over their 27 combinations. It starts with exactly the odds the three give today |
| B2 | Turn and pitch are rolled without knowing this frame's keys | **Aim:** the hands' layer that makes the turn's 61 and the pitch's 35 scores also reads the body that will play (after the fingers' 100 ms holds, by the game's own rule). New weights start at zero |
| B3 | Fire is rolled without knowing this frame's keys or aim | **Fire:** its score also reads the body and the turn and pitch steps just drawn. New weights at zero |

These are the hands' own output weights, learnt at the hands' own rate, with no cost on their size. Update 0 plays exactly as
3.0c's end.

### C. What he is told (proposed; `DETAILS.md` 3)

| # | Input | Count |
|---|---|---|
| C1 | The enemy's slide across his view, left-right and up-down, each split into the part from the enemy's motion (as old as his reaction time) and the part from his own (now) | 4 |
| C2 | His sideways and closing speed against the line to the enemy; the time until he lands | 3 |
| C3 | What each key would do: the left-right slide 100 ms from now if he holds strafe left, nothing, or strafe right; the up-down slide if he jumps now | 4 |
| C4 | **Hearing: coming or going**, live (always 0 today): the change in distance to the sound's source since the last sound from the same player, with an error of 80 units a second and a "no trend yet" flag (the design of W-042). **Decided**; the owner calls it the biggest fix | 1 + flag |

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

### F. The pay (proposed)

3.0c's, less the pay for taking the big items in order (the term the trainer books as `big_order`, 2.4% of the pay's size; taken
to be `BIG_PICK_SEQ`, its code not read): it pays an item round as such. The judge stays
through 3.1 (decided 12-05): the critic's win part that replaces it is trained in 3.1.

### G. The run's machinery

The carried trainer (W-045); values that change during the run in the run's own schedule file; the pinned interpreter (Python
3.12.7, numpy 2.0.2, scipy 1.13.1); `tools/run/reaper.py` in the start script; rule 21's comparisons played at the end
unasked.

## Stages

| Updates | What moves |
|---|---|
| 0 | A1 (the enemy's way), A3 (holding places out), B and C in at zero weight, C4 live, E, F |
| 0 to 25, straight lines | The dice's memory 0 to 127 ms; the movement network's add in contact 1 to 0 |
| 25 to the end | Everything held |

The length is the owner's. Nothing holds or steps back on its own.

## Checks

200 games every 20 updates on the ten maps against **3.0c's end under its own saved settings** (fresh dice, its own targets and
movement network): the start is the control. Every fourth also against 2.2e's end. At the end, unasked: 3.0d's end in 3.0c's own
game, and each seat under its own hand.

## Read at every check, both seats, beside the record

| Readout | For scale (not a target) |
|---|---|
| Share of time his target is the enemy: in all, in contact, when ahead on stack | 3.0c: 3.6%; 5.7% of his target changes in contact; 4.9% |
| Frags within 10 s of a contact that began with the enemy as his target; fights begun ahead against behind | New |
| Out-stacked: he dies; the weaker side hits first | 3.0c 0.42 (pros 0.30); 0.33 (pros 0.47) |
| The movement network's add in contact | To zero by update 25 |
| In contact: share of time he moves sideways with the enemy; the whole slide against the enemy's part; frames his view takes to answer his own strafe | New |
| Hit rate and the view's change of speed in the air and crouched against standing | New |
| Lightning, machine gun and rocket hit rates; lightning shots a minute | 3.0c 42% / 37% / 47%; 144 |
| The view's change of speed, typical and large; share of view speed the enemy's motion explains | 3.0c 1.23 / 4.27; 0.36. 2.4i 0.61 / 2.2; 0.55. People 0.4-0.5 / 1.4-1.9 |
| The spread of his turn odds; weight on both sides; most likely step the fastest; the spread on the 4 frames before a rocket | 3.0c 4.65 degrees a frame; 3.0b 39%; 3.0c 29%; new |
| The size of the new weights (B2, B3, C); how far the body's odds are from the product of three keys | Zero at update 0 |
| Mega and red armor shares, speed, key changes refused, empty weapon in hand | 3.0c 52% / 39%, 309, 36%, 1.35% |

**Shown wrong, reported at once, at update 40:**
- his share on the enemy when ahead has not at least doubled (4.9%);
- the record against 3.0c's end under 40% (rule 18), or lightning shots a minute falling as in 3.0b (180 to 38);
- lightning under 30% or rockets under 45%;
- the spread of his turn odds still above 4;
- the new weights still near zero.

## Set by hand or assumed, and what would show it wrong

| Part | Assumed | Shown wrong by |
|---|---|---|
| He does not choose the enemy because the choice is useless and his legs are not his in a fight | His numbers (`EVIDENCE.md` 1) and the code's path | A1 and A2 in, the movement network's add at zero in contact, and his share on the enemy does not move |
| His score for "the enemy" can rise in a short run | It starts at a size of 0.45 against the item scores' 19.5 | The share flat at update 40. Nothing forces it (rule 14) |
| Contact is "seen in the last 2 seconds" | The game's own value | His legs snapping to a route each time the enemy steps behind a pillar for longer |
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
- **The first checks dip** for A2 and A3 as well: they change his play as their dials move.
- **Where to go is still a sum of parts trained apart** (the hands' scores, the item picker, the slow plan, the fight lever), and
  the kept random numbers still hold his target. 3.0d makes the enemy worth choosing; it does not rebuild the chooser. The meld does.
- **The judge still pays for stack at pickup** through 3.1.
- **Two collectors do not punish each other in self-play.** 3.0d gives him the means to hunt; whether hunting wins depends on
  opponents that make collecting lose, and those come after the meld.
- **The joint choice is one frame deep.** A strafe he will start next frame is not known to this frame's aim; the C3 inputs
  cover part of that.
- **Not read by the design session:** the fight options' code, the item picker's training, the pay's code line by line, how many
  standing points a map has (the size of A1's ways). `REVIEW.md` lists them.

## Research check

1. **The game.** No rule of the game changes. A1 uses the game's own walking ways; A2's contact is the game's own.
2. **What wins.** A duel is won by frags; control of items is a means to uneven fights (`CLAUDE.md` rule 16). A player ahead on
   stack who does not go to the enemy does not turn the stack into frags.
3. **The player's view.** A person mirrors the enemy's strafe so the mouse has less to do (the owner, 12-07); a person knows what
   his own keys will do to his view. The slide is worth 0.92 degrees a frame at 320 units a second and 500 units.
4. **In and out of control.** A1 gives the player in control the hunt; nothing here teaches the player out of control to hide.
5. **Self-play equilibrium.** The only pay change removes a pay for an item round. See the weakness on two collectors.
6. **Bot precedent.** AlphaStar and OpenAI Five choose the parts of one action in order, each read with the ones before, and draw
   no strategy label by dice (`docs/design/STRATEGY_PLAN.md`). Noise that is linked over time is used for the same kind of
   learner on real robots to stop shaking (Raffin et al. 2021; Eberhard et al. 2023; Hollenstein et al. 2024): cited from memory,
   not re-read for this card.
7. **Rule 13.** People's recordings set no target here. A3 removes the pros' spots from his choices. The pros' data that still
   reaches other inputs is left for the new network (`WORKLOG.csv` W-040).
8. **Rule 14.** Nothing is dealt and nothing holds him to an action: A2 takes a helper's push away, D changes how his own odds
   are drawn, B and C start at zero and are learnt by pay.

## Before the start

1. **Off = identical:** memory 0, the new weights at zero, the dials at their start, A1, A3, C4 and F switched to 3.0c's: a replay
   equal to 3.0c's end action for action. And the trainer's own proof (W-045): two updates from 3.0c's end equal the first
   repository's.
2. The dice are honest: on fixed odds, a million steps come out in the odds' own shares at memory 0 and 127.
3. The keys the draw says will play are the keys the game then plays, on every frame of a recorded game.
4. A test for each new name (rule 8): each input against its definition; "the enemy" leads to the believed place; in contact the
   movement network's add is its dial times what it was.
5. The learner's odds for body, aim and fire, recomputed from what was stored, equal the odds drawn from.
6. The start script's dry run; two updates at full size.
7. A check of the start save against 3.0c's end gives about 50%.

## The owner's decisions so far

- 3.0d trains here on the carried trainer and is its proof (W-044, W-046).
- The fixes of section E; "coming or going" live is the biggest (W-046).
- 3.0d's end is the meld's teacher (W-046).
- Movement and aim are decided together, jump and crouch included, fire as well; built whatever a measurement says (W-048, W-049).
- "The enemy" takes him to the enemy's believed place; the movement network does not overwrite him in a fight (W-049).
- The aim's dice with a memory: liked; the exact numbers not yet answered.

## Forks for the owner

1. The dice's memory at 127 ms and the 25-update ramp.
2. A3 (the holding places out now) and F (the order pay cut): in 3.0d, or left to the meld.
3. The control for the checks: 3.0c's end (proposed), with 2.2e's end every fourth.
4. The length of the run.
