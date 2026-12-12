# 3.0e: his aim at range, and whether the aim config should change

**Status 2026-12-11: the design session's recommendation, for the owner and for Gemini's review. Nothing here is built or decided.**
The owner, 12-11: "We can reopen the reaction time delay and other delays. I want to make sure this works"; "I honestly do not
mind changing the aim config".

## What was measured (W-130, `measure/rail_triggers.md`)

3.0d's end against itself, the real game, ten maps, 277,624 frames with the enemy noticed in view. For each frame: would a rail
leaving on that frame, at the view a shot really leaves with, truly hit?

| Distance | Frames | A hit is available | His median error left-right | The enemy's half width | His view's turn a frame, median / 90th |
|---|---|---|---|---|---|
| Under 400 | 138,378 | 49.7% | 4.0 deg | 4.2 deg | 2.2 / 7.6 deg |
| 400 to 768 | 113,365 | 32.0% | 2.4 deg | 2.0 deg | 1.2 / 4.6 deg |
| 768 to 1,200 | 22,769 | 15.2% | 2.5 deg | 1.1 deg | 0.7 / 4.4 deg |
| Over 1,200 | 3,112 | 4.0% | 5.4 deg | 0.7 deg | 0.6 / 6.3 deg |

A rail fired when the flag is on truly hits: on the place he sees 60.1%; on the predicted place 76.7%; on the predicted place after
this frame's turn 77.9%. Against an enemy crossing at 250 a second or more: 40.7%, 79.1%, 78.8%. At 768 to 1,200: 45.0%, 56.6%,
62.7%. Windows in which a hit is available last a median of 3 frames; 41% last 4 or more.

## What it shows and what it does not

1. **The stale place was a real limit and change 18 removes it.** Nothing more to do.
2. **Beyond lightning's reach his crosshair is off by more than twice the enemy's width.** A hit exists on about 9 frames of a
   rail's 60-frame reload.
3. **It does not show that his eyes or his hand cause that.** Three reasons:
   - **By the settings' own arithmetic the eyes' and the hand's noise are small there.** The sight error is 0.25 of the enemy's
     half width (`AIM3_SIZE_B` x `PERCEPT_SIGMA`): about 0.3 deg at 1,000 units. The hand's noise is 5% of the view's movement plus
     0.015 deg a frame (`MOTOR_NOISE`, `MOTOR_BASE`): about 0.05 deg at his median turn there. His median error is 2.5 deg.
   - **It is not the stale place either.** At 768 to 1,200 a hit is available on 15.9% of frames against a nearly still enemy and
     13.6% against a fast-crossing one.
   - **Nothing paid him to aim there.** Beyond 768 lightning deals nothing, and 3.0d held lightning on 67% of those frames. His
     far aim is behaviour that pay never shaped.
4. **So what is left is his own choice of turn:** the spread of the odds he gives the turn's 61 steps, drawn afresh (through the
   dice, memory 127 ms) every frame. The trainer's record puts the drawn turn's spread at about 6.5 deg a frame with the enemy in
   view, and odds on both sides on a third of those frames (`d30.turn_sd_view`, `two_sided_view`); what those two numbers count
   exactly is not read from the code yet.

## Recommendation

**Do not change the eyes or the hand before the start.** No value in `[player.eyes]` or `[player.hand]` accounts for the error, so
changing one now would be a guess. What can account for it is his own turn odds, and 3.0e already changes what shapes those: a
final aim layer of his own for rail, an aim point that is where the enemy is, half his games without lightning so that far aim is
paid for the first time.

**Three actions:**

1. **Start 3.0e as built.**
2. **One more measurement on 3.0d's end, read-only, before or beside the run's first updates:** at 768 to 1,200 units, split his
   crosshair error into its sources: the spread of his own turn odds (what he would do with a perfect hand and perfect eyes), the
   dice's memory, the hand's two stages, the hand's noise, the sight error. It says which part to change if rail fails.
3. **The same rail measurement on his saves at updates 20 and 40,** in games without lightning, on the cores the trainer does not
   use. The number to watch: the share of frames a hit is available at 768 to 1,200 (15.2% in 3.0d) and his median error against
   the enemy's half width (2.5 against 1.1 deg).

**If rail's far aim has not tightened by update 40,** the change is chosen by action 2's split:

| If the error comes from | The change |
|---|---|
| The spread of his own turn odds | How the played turn is drawn from his odds: a steadier draw for small corrections (a hand's noise grows with the size of the movement; his draw's does not). A design to make then, not a number to turn |
| The hand's second stage (4 Hz) or its inertia | `HB_FC`, the first stage's inertia |
| The hand's noise | `MOTOR_NOISE`, `MOTOR_BASE` |
| The sight error | `AIM3_SIZE_B` |
| The delays | `REACT_MS`, with a delay on the hand in its place (a shorter sight delay alone makes him faster than people) |

## What would show this recommendation wrong

- Action 2 finds a large part of the error in the eyes or the hand after all: then that value changes before or early in the run.
- In games without lightning at update 20 he holds rail beyond 768 and the hit-available share has not moved from 15%: pay is not
  tightening it, and the draw is the next thing, without waiting for update 40.
