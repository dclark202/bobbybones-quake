# 3.0d: the aim changes, exactly

**Status: proposed 2026-12-07, not decided. Part B is withdrawn (owner 12-07, `WORKLOG.csv` W-049): it is replaced by
`docs/design/FIGHT_PLAN.md` N2 and N3. Parts A and C stand as proposed.** Nothing here is built. `WORKLOG.csv` W-046 (the fixes, decided), W-047 (the
strafing measurement, running), W-048 (movement and aim decided together, the owner's decision). Read from the carried game on
branch `carry` at `01790e2` (`game/game_hand.py`, `game/game_keys.py`, `game/game_base1.py`, `game/inputs_declared.py`) and the
first repository's trainer (`sim/train_duel_rnn.py` 3577-3590, 9055-9078).

Three changes, opening together: **A** the dice on the aim get a memory; **B** the aim's odds are read after the keys, so body and
aim are one joint choice; **C** seven inputs that tell him how his body and the enemy move the target across his view. The hand
(`aim_1.0`), the eyes, the fire key and the weapon key do not change.

## Today, for reference

Every 25 ms the network gives odds for each output and each is drawn on its own, with a fresh roll: forward/back (3), strafe (3),
jump/crouch (3), turn (61 steps, -60 to +60 degrees a frame, ordered), pitch (35 steps, ordered), fire, weapon key, walk, lift.
The drawn turn and pitch steps go through the hand: the view's speed keeps 75% of its last value and takes 25% of the step (80% for
steps up to 1 degree), is capped at 30 degrees a frame, then passes a smoother of 4 Hz that opens by 0.5 Hz per degree a frame;
then hand noise and the pad. The keys go through the fingers' 100 ms holds inside the game (`limit_keys`).

## A. The dice on turn and pitch get a memory

**A1. One kept number per seat for turn, one for pitch**, called his lean: `z`, a number that over time is spread like a bell
curve around 0.

**A2. Each frame the lean drifts:** `z = r * z_before + sqrt(1 - r*r) * fresh`, `fresh` a new bell-curve number. With `r = 0` this
is today's fresh roll. A new life or a new round starts with a fresh `z`.

**A3. The step played:** the lean is turned into a position between 0 and 1 (`u` = the share of a bell curve below `z`). His odds
for the 61 turn steps are laid side by side from the leftmost step to the rightmost, each as wide as its odds. The step played is
the one `u` falls in. The same for pitch over its 35 steps, with its own lean.

**A4. The memory is the hand's own lag, computed, not picked:** the two filters of `aim_1.0` at rest lag 87 ms (the 75% keep) and
40 ms (4 Hz): 127 ms. `r = exp(-25 ms / memory)`: 0.821 at 127 ms. One per-player setting, `AIM_DICE_MEMORY_MS`, in the settings
file's per-player block beside the hand and the eyes, so a saved network carries it (rule 10): 2.2e's end and older opponents play
with 0.

**A5. No clock and no list of events rerolls it.** What interrupts a lean is his own odds: when they move, the step at the same
position moves the same frame.

**A6. On the run's schedule:** memory 0 at update 0 to 127 ms at update 25, in a straight line; then held.

**A7. One draw function** for training, the checks and the server (today there are three: the trainer's, `test_suite`'s, the
server plugin's).

What stays true: each frame's step is an exact draw from that frame's odds (over time `u` is at every value equally), so his odds
mean what they mean today and nothing is chosen for him.

## B. Body first, then aim: one joint choice

**B1. The order inside a frame:**
1. The network reads its inputs and gives its odds, as today.
2. Forward/back, strafe, jump/crouch and walk are drawn, with fresh rolls as today.
3. The keys that will play are worked out: a finger still inside its 100 ms hold plays the key it holds; a free finger plays the
   key just drawn. This is the game's own rule (`limit_keys`), split so the draw can ask it without changing the game's state.
4. **The aim's odds are made with those keys known:** a new small part, "aim after keys", reads the hands' memory (512 numbers) and
   the keys that will play (11 numbers: forward/none/back, left/none/right, none/jump/crouch, walk or not) and adds to the turn's
   61 scores and the pitch's 35 scores. Shape: 523 in, 128 wide, 96 out.
5. Turn and pitch are drawn from those odds through the dice of A.
6. Fire, weapon key, lift and the target: as today.

**B2. It starts at nothing:** the part's last layer starts at zero, so at update 0 his odds are exactly 3.0c's end's.

**B3. Why this makes the two one choice in both directions:** the odds of a body-and-aim pair are (the keys' odds) x (the aim's
odds given those keys). Any joint choice can be written that way. The keys are then learnt knowing what aim follows each of them,
and the aim knows the body it has to cancel or use. AlphaStar and OpenAI Five tie the parts of one action the same way.

**B4. Jump and crouch are in it** as the third key. No rule and no pay line for or against them.

**B6. The same part also adds to the keys' scores (added 12-07 after the owner's question: as first written the part only
adjusted the aim, which is half of "decides the two together").** Before the keys are drawn, a second output of the part, read
from the hands' memory alone, adds to the scores of forward/back, strafe, jump/crouch and walk (11 scores); its last layer starts
at zero too. So his keys in a fight are the sum of three things: the hands' own key scores, the movement network's push, and this
part's add. The part is the only one of the three that is trained with the aim it leads to.

**B7. Its adds are held small by a cost on their size** (the squared size of what it adds to the keys' and the aim's scores), so
it stays a correction on the hands and does not grow into a second decider pulling against them. The item picker's add carries
such a cost in 3.0c's settings (`H2_L2` 0.01; how it is applied was not read). Weight: the item picker's, set by hand. Shown wrong
by the adds still near zero at update 40 (too heavy) or over the movement network's alarm size of 40 (too light).

**B5. The movement network's push fades out while he sees the enemy** (from W-047's code reading, first repository at `47f2017`:
`sim/train_duel_rnn.py` 3481-3506, `sim/duel_env.py` `_trip_goal` and `note_hunt`, `sim/legs_unify.py` 9-14). The movement network
bolted to the hands never drives him, but on every frame where his target has a way it adds into his memory's input and onto his
own scores for forward/back, strafe, jump/crouch and **turn**. With the target "the enemy" it walks to the item or holding place
nearest the enemy's believed place and the push goes on through the fight (seeing the enemy marks the hunt arrived, not ended).
Its mapping also pushes against crouch on every such frame. So in a fight a route-walker is pushing his legs and his mouse.
Proposed: while he has noticed the enemy in view, all three of its adds (into his memory, the weighted choice, the direct layer)
are multiplied by a dial that goes from 1 at update 0 to 0 at update 25 on the run's schedule; out of sight of the enemy it pushes
as before. This removes a helper; it holds him to nothing. Not measured: how large the push is in a fight and on what share of
fight frames it is on; both are read at every check (F). Costs: it is the one change here that is not "off = identical" once the
dial moves, and he may walk worse in fights before the new part learns.

## C. Seven new inputs

For a seat that has noticed the enemy (the `enemy` group's rules: the enemy's place and speed as old as his reaction time; all zero
when not noticed), with the line from his eye to the enemy's seen place and its length `d` (at least 50 units):

| # | Input | What it holds | Scale |
|---|---|---|---|
| 1 | Slide left-right, the enemy's part | How fast the enemy's own motion moves him across the view: his seen speed sideways to the line / `d`, in degrees a frame (left +) | / 2, clipped at 3 |
| 2 | Slide left-right, his own part | The same from his own speed now, sideways to the line, with the sign that makes 1 + 2 the whole slide | / 2, clipped at 3 |
| 3 | Slide up-down, the enemy's part | The enemy's seen speed up or down across the line / `d`, degrees a frame | / 2, clipped at 3 |
| 4 | Slide up-down, his own part | The same from his own speed now: a jump, a fall, his eye going down or up as he crouches or stands | / 2, clipped at 3 |
| 5 | His sideways speed to the line | Units a second, left + | / 400, clipped at 3 |
| 6 | His closing speed | Units a second toward the enemy + | / 400, clipped at 3 |
| 7 | Time until he lands | Seconds until his feet reach the floor under him, from his height and vertical speed under the game's gravity; 0 on the ground | capped at 1 |

For scale: strafing at 320 units a second with the enemy 500 units away is 0.92 degrees a frame of slide (input 2 at 0.46); at 300
units, 1.53. Crouch needs no input of its own: he already has "crouched" and "jump / crouch held", and its effect on aim arrives in
input 4. The first layer's seven new columns start at zero, so update 0 is unchanged. Their averages and spreads are measured on
3.0c's end before the start (the same job as the 54 unmeasured ones, W-046).

## D. The learner

- The stored choice and its credit are as today for every output. For turn and pitch the odds are recomputed with the keys that
  played (stored per frame), so what the learner scores is what was drawn from.
- Each turn and pitch step is credited as a draw from that frame's odds. Each is one, taken alone; but with a lean the frames are
  linked, and the learner does not know it. Approximate, as the item picker's kept numbers were (W-021).
- The check that the learner's odds equal the played ones (`unify.first_err`) must stay under 1e-3.

## E. Tests before the start (rule 20)

1. Memory 0, the part at zero, the new columns at zero: a replay identical to 3.0c's end, action for action.
2. The dice alone: over 1,000,000 frames on fixed odds the steps played have the odds' own shares (to 3 places), at memory 0 and 127.
3. The split key rule gives the keys the game then plays, on every frame of a recorded game.
4. Each new input against its definition on a recorded game (a name test each, rule 8).
5. Two updates at full size; the start script's dry run.

## F. Read at every check, both seats

Beside 3.0c's readouts (hit rates, lightning shots a minute, the view's change of speed, the share the enemy's motion explains):
- The spread of his turn odds (3.0c's end: 4.65 degrees a frame), the share of frames with weight on both left and right (3.0b: 39%),
  the share whose most likely step is the fastest (3.0c: 29%), direction flips a second of the odds' average (3.0b: 9.3).
- The same spread on the 4 frames before a rocket shot.
- The size of what the "aim after keys" part adds; the size of the new columns' weights; the share of fight frames with the
  movement network's push on, and its size there.
- The share of fight time he moves sideways with the enemy; the size of the whole slide against the enemy's part alone; the frames
  his view takes to answer his own strafe; hit rate and change of view speed in the air and crouched against standing (W-047 sets
  the scale).

**Shown wrong, reported at once, at update 40:** his turn spread still above 4; lightning shots a minute falling as in 3.0b
(180 to 38); lightning hit rate under 30%; rockets under 45%; the part's add and the new columns' weights still near zero.

## G. Set by hand or assumed

| Part | Assumed | Shown wrong by |
|---|---|---|
| A lean that lasts as long as the hand's lag makes wide and two-sided odds cost hits | Model of the hand's two filters: with fresh dice a 4.65 spread reaches the view as 1.44 degrees a frame of wobble, with a 150 ms lean as 3.56 | The spread not falling while his hit rate does |
| Narrow odds are the cure for the jitter | Same model: spread 2.0 gives a view changing speed by 0.27 typical, 1.0 gives 0.14, under any dice | A narrow spread with the view still changing by more than 1 |
| 127 ms | The hand's lag at rest; the smoother is faster at speed, so the true lag is shorter in a fast turn | A check at 60 ms and at 250 ms after the run |
| 25 updates of ramp | 3.0a's, 3.0b's and 3.0c's | A dip at update 20 is expected |
| A part and inputs that start at zero get learnt | 3.0c's finger inputs started the same way and moved key refusals only from 39% to 36% in 145 updates | Their sizes at update 40 (F) |
| Rockets are not hurt | 3.0b's hand took lightning to 17% and left rockets at 45.5%; a decided aim is the same step at every position | Rockets under 45% |

## H. Weaknesses, unasked

- **His lightning will get worse before it gets better.** 3.0c's end plays wide, two-sided odds that the hand hides today. The ramp
  spreads the cost; it does not remove it. 3.0b gave up the lightning gun under a hand that hurt it.
- **The learner's credit under a lean is approximate** (D).
- **Things that start at zero may stay small in a short run** (G). If so the fix is their own step size, not a longer run.
- **3.0d changes many things at once:** the new trainer, the fixes of W-046, A, B and C. The readouts of F are there to tell them
  apart; the record alone will not.
- **Conditioning on the keys is one frame deep.** A strafe he will start next frame is not known to this frame's aim.

## I. The ideal, in the melded network (for the hands' page)

One hands network, 512, 40 times a second, no movement network beside it. One choice a frame in two linked steps: the body as a
single output over every key combination (forward/back x left/right x jump/crouch x walk, 54 options), then turn and pitch read
from the same memory with that body choice, through the dice with a lean. The slide inputs from the first update. The critic
judges body and aim as one action.
