# 3.0c: the game set right, from 2.2e's end (card, draft for the owner's go)

**Status: draft, 2026-12-06. Not built, not started. The aim row waits on the learning test (`WORKLOG.csv` W-023). The forks at
the end are the owner's.**

3.0c changes **the game**; 3.1 (the meld) changes **the network**. Every change to what he senses, how his hand and keys work,
what rounds he plays and how he is taught goes in here, into the old network, in the first repository's simulator. That simulator
is what this repository's game is then carried over from by cuts, so each fix is made once. The new head (it weighs the rows; no
target is drawn), the enemy row's real route, the truth-seeing critic and the new shape are the meld's and are **not in 3.0c**.

## The owner's page

| | |
|---|---|
| **Started from** | 2.2e's end (first repository, `data/sim_runs/duel_gru_2_2e/keep/policy_end_22e.pt` + `opt_end_22e.pt`, update 88), converted as for 3.0a and 3.0b: his play identical to 2.2e's at update 0 |
| **The aim** | A network that plays the game generation 3 keeps, with an aim that feels natural to play against and a hitscan between 2.4i's and 3.0b's. Its end is the meld's teacher and the baseline the meld is compared with |
| **How it is judged** | The owner's play test. Before that: games against 2.2e's end in the same game (adaptation, not strength) and the view and weapon readouts below |
| **Checks** | 200 games every 20 updates against 2.2e's end; every fourth also against 2.1d's end |
| **Length** | The owner's call (3.0b: 120 updates or 14 hours) |
| **Where it runs** | The first repository's simulator and trainer (this repository has no code yet); its record, card and decisions are here. Fork 6 |

## Every change from 2.2e

"3.0a" and "3.0b" mark changes those runs already made from 2.2e and that 3.0c keeps; **new** marks today's.

### The hand and the eyes

| Part | 2.2e (aim4) | 3.0c | From |
|---|---|---|---|
| The hand | Inertia 0.75 / 0.2, then a 4 Hz smoother that opens with speed | **`aim_1.0`: 2.4i's hand as it ended** (the same chain: inertia 0.75 / 0.2, one stage at 4 Hz plus 0.5 Hz per degree a frame while view and command go the same way; hand noise 5% of view speed + 0.015°), unless the learning test shows a clear and equally simple gain. Every value is checked against 2.4i's live file before the build | **new** (replaces aim6 in 3.0a, aim7 in 3.0b) |
| Mouse steps | 23 yaw, 15 pitch | 61 yaw, 35 pitch; the new steps start closed and open on a dial over updates 0 to 25 (3.0a's way, not 2.4i's bias lift, which 3.0a's audit found pushed the new steps to 52% of his turns) | 3.0a |
| Reaction and notice | 100 ms place, 175 ms speed, 0 for events; notice 175 ms | 100 ms for everything that comes from the enemy; notice 175 ms (3.0a's and 3.0b's eyes). 2.4i itself played 75 / 125 ms. Fork 1 | 3.0a |
| Sight error | 0.31 x the enemy's half width, plus slip, off-centre and focus terms | By the enemy's apparent size only | 3.0a |
| Zoom | He could zoom | Taken out | 3.0a |
| Mouse pad | 240° | 600° | 3.0a |
| Top turn speed | 1,200° a second | The same | |

### The keys

| Part | 2.2e | 3.0c | From |
|---|---|---|---|
| How often keys are read | Every 100 ms | Every 25 ms | 3.0a |
| Whole-hand limit | | 64 key actions a second | 3.0a |
| Each finger's hold | | 100 ms after it acts | 3.0a |
| The fire finger's hold | 175 ms | **100 ms** | **new** (owner) |
| Weapon keys | Shared the strafe-right finger | A 100 ms hold of their own | 3.0b |
| A jump | Held jump hops | Needs a press | 3.0a |
| **What he knows of his own fingers** | To be read from code before the build | **For each finger: whether its key is down, and the time until it is free, as inputs** | **new** (owner) |
| **A locked finger** | A draw that asks for a change is thrown away (39% of his key changes at 3.0b's build) | **The learner records no choice for a finger on a frame where it is locked** | **new** |

### What he senses

| Part | 3.0c | From |
|---|---|---|
| 30 sight rays to 3,000 units; 16 wall rays round his body | In | 3.0a |
| Cover inputs; rocket splash aim on an enemy he believes is there | In, reading the brain's belief | 3.0a, 3.0b |
| A rail trail he sees starts the enemy's reload timer | In, after his reaction delay | 3.0a |
| Nothing about an enemy event reaches him faster than his reaction time | In | 3.0a |
| **His own rockets** | **Given only while in his view** (today: always) | **new** (owner: repair) |
| **The dodge inputs** | **From the enemy as he sees him** (today: the true enemy) | **new** (owner: repair) |
| The learnt code for his map cell and the enemy's | Kept (owner: "this is map knowledge, a crucial part of the game") | |
| The movement network's two reload inputs | Off | 3.0b |

### The physics

| Part | 3.0c | From |
|---|---|---|
| Crouch: no standing under a low ceiling, double fall damage when landing crouched, the smaller box for shotgun pellets | In | 3.0a |

### The pay

| Part | 3.0c | From |
|---|---|---|
| The three sight pays (knowing where he is, pre-aiming, watching) | Retired | 3.0a |
| Everything else | 2.2e's, the judge and the cost for living without a big weapon included (owner: "leave as is"; one pay change after 3.1) | |

### The rounds

| Part | 2.2e and 3.0a | 3.0b | 3.0c |
|---|---|---|---|
| Whole games / pro starts / fight starts | With plain rounds and scripted item runners by a trainer fault | Asked 65 / 15 / 20; played 51 / 49 (pro and fight starts together), cause not found | **50 / 25 / 25 (owner).** The cause of 3.0b's gap is found in the build, and the mix as played is read at every check. Fork 2: what "random fight start" means |

### The learning

| Part | 2.2e | 3.0c | From |
|---|---|---|---|
| Bonus for a wide distribution | 0.00125 on jump/crouch, turn and pitch; 0.0025 on the weapon key | **None on turn and pitch.** Jump/crouch and the weapon key: fork 3 | **new** (owner: "probably agree") |
| The brain's lesson | 35% on people's recordings | **The simulator's truth only** | **new** (owner) |
| The checks | Played a different target rule from training | Built from the training command and verified | 3.0b |
| Everything else in the trainer | 2.2e's | | |

### Left as it is, on the owner's word

The pros' jumps in the routes and the "next jump on his way" inputs (they teach movement). House of Decay and Dismemberment stay
out. The old stack's known faults stay, because the meld replaces the parts they are in: the drawn target with its kept random
numbers, the eight holding places, "the enemy" leading to the nearest item, league opponents on the learner's settings, 54 inputs
with unmeasured averages.

## Stages

| Updates | What plays |
|---|---|
| 0 | Identical to 2.2e's end (shown before the start). From this update: the step tables with the new steps closed, keys every 25 ms with the event delay and the holds, pressed jumps, crouch physics, zoom out, the round mix, the two repairs, the finger inputs at zero weight |
| 0 → 25 | On the clock, each on its own dial: `aim_1.0`'s values from aim4's; the new steps open; the new senses open; the three pays and the width bonus on turn and pitch go to 0 |
| 25 → end | Everything held |

## Read at every check, both seats, beside the record

| Readout | For scale (not a target) |
|---|---|
| Lightning and machine gun hit rate, each seat's own | 2.4i 37-41%; 3.0a 31%; 3.0b 17% |
| Lightning shots a minute | 3.0b fell from 180 to 38 |
| The view's change of speed, typical and large, lightning firing with the enemy in view | People 0.4-0.5 / 1.4-1.9; 2.4i 0.61 / 2.2; 3.0a 3.4 / 19.5 |
| Share of his view speed explained by the enemy's motion | People 0.26-0.56; 2.4i 0.55; 3.0a and 3.0b 0.07 |
| Share of frames whose most likely turn step is the fastest; the spread of his turn distribution | 3.0b 34%; 5.6° a frame |
| Speed, time above 400 u/s, mega and red armor shares | The control's |
| Key changes asked and refused | 3.0b's build 39% refused |
| Empty weapon in hand, each seat's own | 3.0b rose from 5.6% to 12.9%, cause not found |
| The round mix as played | 50 / 25 / 25 |
| Target changes a minute | 3.0b 68 |

**What would show the aim wrong, reported at once:** after 40 updates his view still changes speed by more than 1.5 typical, or
his lightning hit rate is under 25%, or his lightning shots a minute are falling as in 3.0b.

## Set by hand or assumed, and what would show it wrong

| Part | Assumed | Shown wrong by |
|---|---|---|
| 2.4i's hand gives a natural aim to a network from 2.2e | It did for 2.4i, which the owner played ("pretty solid, the LG felt good") | The view readouts above. 2.4i got there over 170 updates from 2.2e (2.4h's 140 and its own 30) in a different build |
| 100 ms eyes with 2.4i's hand | On the rig the hand scored the same with them; the small learner hit 0.366 with them against 0.388 with 75 ms | Hit rate under 25% with a smooth view |
| No width bonus on turn and pitch | Hitting pays enough to keep him trying | His turn choice collapsing early: hit rate flat from the first checks with a narrow distribution |
| The finger inputs let him stop asking for changes he cannot make | He can learn it from the inputs | Key changes refused stays near 39% |
| 50 / 25 / 25 | The owner's | Checks (whole games) falling while training games are won |
| 25 updates of ramp | 3.0a's and 3.0b's | A dip at update 20 is expected and reported, not acted on |

## Weaknesses, unasked

- **No small learner came out as smooth as a person under any hand** in the first repository's test (typical change of view speed
  1.1 to 1.9; 2.4i's hand 1.3 to 1.7). Why 2.4i itself was smooth (0.61) is not explained. It may not repeat.
- **Several things change beside the aim** (the round mix, the width bonus, the finger inputs, the fire finger, the repairs). They
  open together on purpose; if his hitscan or his movement falls, the record alone will not say which did it.
- **Cutting the width bonus has a history.** 2.4h cut it on jump, turn and pitch and lost speed; 3.0a's card names that cut as a
  likely cause, never isolated. Hence fork 3. Time above 400 u/s under the control's at the second check is reported first.
- **The record against 2.2e says only that he adapted.** 2.2e never trained in this game.
- **The old stack's strategy stays as bad as it is** (90 trips a player-minute, 91% abandoned in 3.0b). 3.0c does not touch it.
- **Rule 13** now carries "a round may start from a recorded moment of a game" (owner, 12-06); pro and fight starts rest on it.

## Research check

1. **The game.** No rule of the game changes from 3.0b. Fire finger at 100 ms: the lightning gun and machine gun fire while held,
   so the hold limits taps, not the beam.
2. **What wins.** Aim decides what stack, position and weapon leave over. A hitscan he uses again restores the lightning threat
   at close and mid range that 3.0b lost.
3. **The player's view.** A person cannot see his own rocket behind him or dodge a shot from an enemy he has not seen: the two
   repairs. A person knows which of his keys are down.
4. **In and out of control.** Not touched.
5. **Self-play equilibrium.** No pay changes. The league is 2.2e's anchors and its end.
6. **Bot precedent.** Every shipped shooter bot limits what the bot perceives or the movement it plans, never its raw mouse
   output (`docs/research/AIM.md` section 8); 2.4i's hand is a limit on the output and is taken because it is the one that has
   worked here, not because the precedent supports it.
7. **Rule 13.** People's recordings give delays and holds only; the pros' moments start rounds by the owner's word.

## Before the start

The three tests: an "off = identical" replay in the tree the run starts from; the start script's dry run with the settings check
and the checks' verify; two updates at full size. A network that is played or measured goes through the one entry that maps its
inputs by name. A separate session monitors from update 1.

## The owner's decisions on this card (12-06, `WORKLOG.csv` W-026). Where the text above differs, this wins.

1. **The eyes: 100 / 175 ms** ("seems to be the sweet spot").
2. **The rounds: 75% whole games, 25% pro starts. No fight starts** (a fight start is a pros' moment just after a frag, which is
   not what he took it for).
3. **The width bonus:** cut on turn and pitch; jump/crouch and the weapon key keep 2.2e's.
4. **The pros' preferred paths and times in the routes: dropped.** The jumps and the "next jump on his way" inputs stay.
5. **The length:** 120 updates, or longer; it may run until 06:00 on 12-07.
6. **Where it runs:** the first repository's code, the record here.

7. **`aim_1.0` is 2.4i's hand as it ended with the 100 / 175 ms eyes** ("2.4i with 100/175 is good"). The hand: inertia 0.75 /
   0.2, one stage at 4 Hz plus 0.5 Hz per degree a frame while view and command go the same way, hand noise 5% of view speed +
   0.015°, top speed 1,200° a second, pad 600°, no built-in hitscan lead, the projectile lead kept. The eyes: 3.0b's whole
   (100 ms reaction, 175 ms notice, sight error 0.31 x the enemy's apparent half width, no flinch). No other change to it. The
   learning test was stopped on his word and decides nothing.

8. **The eyes' error and the flinch (owner, 12-06, after decision 7; this wins over it):** sight error **0.25 x the enemy's
   apparent size**; **the flinch as in 2.4i with its cap lowered: 0.008 per damage point, up to 0.25, fading over 0.25 s** ("keep
   the flinch as in 2.4i but lower the cap to 0.25, ignore what I said before"); hand noise as in 2.4i. "The rest looks good."

9. **The hand's stage stays at 4 Hz** ("Keep at 4Hz then"). **The build is approved** ("Otherwise this looks good, have a
   subagent build it. Tell me when it's ready to start"). The length: it stops after a save at 06:00 on 12-07.

**Still open:** the start, which is his. His play test of 3.0b's end (12-06): "the hitscan aim there was dreadful but the rockets
were on point ... whatever we can do to just fix the hitscan problems from 3.0a/b using 2.4i as a possible example is probably
the right idea". So the rocket hit rate (3.0b: 45%) is read beside the hitscan at every check: the new hand must not cost it.
