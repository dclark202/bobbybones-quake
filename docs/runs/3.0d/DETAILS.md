# 3.0d: each change exactly

Proposed, not decided, unless marked. Code references are to the carried game on branch `carry` at `01790e2` (`game/`) and to the
first repository's trainer at `47f2017` (`sim/train_duel_rnn.py`), which is being carried to `teacher/train/` (W-045).

## Today, for reference

Every 25 ms the network gives scores for each output and each is drawn on its own with a fresh roll (`sim/train_duel_rnn.py`
9078): forward/back (3), strafe (3), jump/crouch (3), turn (61 steps from -60 to +60 degrees a frame, in order; `game/
game_base1.py` 75-77), pitch (35 steps, in order), fire (2), weapon key, walk (2), zoom, lift, and five times a second the target
(17). The keys then pass the fingers' 100 ms holds inside the game (`game/game_keys.py` `limit_keys`). The turn and pitch steps
pass the hand (`game/game_hand.py` 325-345, 8-18): the view's speed keeps 75% of its last value and takes 25% of the step (keeps
20% for steps up to 1 degree), is capped at 30 degrees a frame, then a low-pass of 4 Hz that opens by 0.5 Hz per degree a frame
while view and command go the same way; then hand noise and the pad.

## 1. The aim's dice with a memory (card D)

1. **A lean per seat for turn and one for pitch:** a number `z` that over time is spread like a bell curve around 0.
2. **Each frame:** `z = r * z_before + sqrt(1 - r*r) * fresh`, `fresh` a new bell-curve number. `r = exp(-25 ms / memory)`;
   memory 0 gives `r = 0`, today's fresh roll; 127 ms gives 0.821. A new life or a new round starts with a fresh `z`.
3. **The step played:** `u` = the share of a bell curve below `z` (between 0 and 1). His odds for the 61 turn steps are laid side
   by side from the leftmost step to the rightmost, each as wide as its odds; the step `u` falls in plays. The same for pitch
   over its 35 steps with its own lean. The odds used are the final ones, after every add and after section 2's reading of the body.
4. **Nothing rerolls it on a clock or on an event.** What interrupts a lean is his own odds: when they move, the step at the
   same place moves the same frame.
5. **The memory:** the hand's lag at rest, 87 ms (the 75% keep) + 40 ms (4 Hz) = 127 ms, computed by `dice_model.py`'s last line.
   Setting `AIM_DICE_MEMORY_MS` in the per-player block of the settings file; saved with the network (rule 10). On the run's
   schedule: 0 at update 0 to 127 at update 25, a straight line.
6. **What stays true:** over time `u` is at every value equally, so each frame's step is an exact draw from that frame's odds.
7. **One draw function** for training, the checks and the server.

What the model says (`dice_model.py`; fixed bell-shaped odds, the hand's two filters, no enemy and no learning):

| Memory | Spread of the odds, degrees a frame | The view's change of speed, typical / large | Wobble of the view's speed |
|---|---|---|---|
| fresh | 4.65 | 0.52 / 1.20 | 1.44 |
| 127 ms | 4.65 | 0.50 / 1.22 | 3.40 |
| fresh | 2.0 | 0.27 / 0.68 | 0.77 |
| 127 ms | 2.0 | 0.23 / 0.57 | 1.58 |
| fresh | 1.0 | 0.14 / 0.42 | 0.52 |
| 127 ms | 1.0 | 0.11 / 0.29 | 0.86 |

Read: a lean does not smooth the view by itself. With today's wide odds it leaves the frame-to-frame change about where it is
and more than doubles the slow wobble, which costs hits. Under fresh dice the hand hides wide and two-sided odds, so nothing
teaches him to narrow them; under a lean they cost him, and narrow odds are smooth under any dice. The model's fresh-dice figure
(0.52) is under half of what is measured on him (1.23): the rest is his odds themselves swinging and their weight on the fastest
steps, which the bell-shaped model does not have.

## 2. Body, then aim, then fire (card B)

The order inside a frame:

1. The hands read their inputs and memory, as today.
2. **Body.** One draw over the 27 combinations of forward/back (3) x strafe (3) x jump/crouch (3). Its scores are the sum of the
   three keys' scores as today (so the odds are exactly today's product) plus a new 27-wide output of the hands' output layer that
   starts at zero. The movement network's adds, out of contact, go onto the three keys' scores as today. Walk stays its own key.
3. **The body that will play** is worked out by the game's own finger rule: a finger inside its 100 ms hold plays the key it
   holds; a free finger plays the key just drawn. `limit_keys` is split into a part that only answers this and the part that
   changes the game's state.
4. **Aim.** The turn's 61 and the pitch's 35 scores are the hands' as today plus new weights that read the body that will play
   (11 numbers: forward/none/back, left/none/right, none/jump/crouch, walk or not) together with the hands' memory. New weights
   start at zero. Then turn and pitch are drawn through the dice of section 1.
5. **Fire.** The fire score is the hands' as today plus new weights that read the body that will play and the turn and pitch
   steps just drawn (as their degrees a frame, and the hands' memory). New weights at zero.
6. Weapon key, lift and the target: as today.

For the learner: the stored choices are as today plus the body that played; the odds of body, aim and fire are recomputed in the
same order from what was stored. A locked finger still records no choice (3.0c's key sets): over the body's 27 odds, the set of
combinations that would have played the same. No cost on the size of the new weights; they are trained with the hands' own step.

Form of the new weights (for the build; proposed): one hidden layer of 128 between (the hands' memory, 512, and the 11 or 13 new
numbers) and the added scores, its last layer at zero. The alternative, new columns on the existing output layer, cannot make the
right answer depend on the distance to the enemy and the key together.

## 3. The inputs (card C)

For a seat that has noticed the enemy (the `enemy` group's rules: his place and speed as old as the seat's reaction time; all
zero when not noticed), with the line from his eye to the enemy's seen place and its length `d` (at least 50 units):

| # | Input | What it holds | Scale |
|---|---|---|---|
| 1 | Slide left-right, the enemy's part | The enemy's seen speed sideways to the line / `d`, degrees a frame (left +) | / 2, clipped at 3 |
| 2 | Slide left-right, his own part | The same from his own speed now, signed so that 1 + 2 is the whole slide | / 2, clipped at 3 |
| 3 | Slide up-down, the enemy's part | The enemy's seen speed up or down across the line / `d` | / 2, clipped at 3 |
| 4 | Slide up-down, his own part | From his own speed now: a jump, a fall, his eye going down or up as he crouches or stands | / 2, clipped at 3 |
| 5 | His sideways speed to the line | Units a second, left + | / 400, clipped at 3 |
| 6 | His closing speed | Units a second, toward the enemy + | / 400, clipped at 3 |
| 7 | Time until he lands | Seconds until his feet reach the floor under him, from his height and vertical speed under the game's gravity; 0 on the ground | capped at 1 |
| 8, 9 | Hearing: coming or going, and "no trend yet" | The change in distance to the sound's source since the last sound from the same player, per second, with an error of 80 units a second; the flag is 1 until a second sound from him (W-042's design). **Decided** | as W-042 |

For scale: strafing at 320 units a second with the enemy 500 units away is 0.92 degrees a frame (input 2 at 0.46); at 300 units,
1.53. Crouch has no input of its own: he has "crouched" and "jump / crouch held" already, and its effect on aim arrives in input
4. The first layer's new columns start at zero. Averages and spreads are measured on 3.0c's end's play before the start.

Cut after the review: four inputs for "what each key would do" (the slide 100 ms on under each strafe key, and under a jump).
They can be worked out from inputs 2, 5 and 7 and the distance, they ignore walls and ramps, and they can be added later at zero
weight if the body's choice turns out to need them.

## 4. The enemy as a target; the movement network in contact; the holding places (card A)

**A1.** Today `_trip_goal` (first repository `sim/duel_env.py` 8099-8130) turns the target "the enemy" into the route goal
nearest in seconds to the believed place ("there is no row for an arbitrary point"), and with `FIGHT` on the believed place is
replaced by the chosen fight option's point. In 3.0d the goal is the standing point nearest the believed place itself (the seen
place while seen), and the fight options' points no longer replace it. The game needs the seconds and the first step from any
standing point to any other, per map, made once and kept on disk; the routes' inputs for that target read the same table.
The tables are made from the full route graph the item ways use (teleporters, jump pads, the open jumps), not the walking-only
table in the map files; the maps have 849 to 1,827 standing points (the review's count, not re-counted). The review reads the
fight options as never chosen in 3.0c (`cmb_k` is 0 everywhere), so nothing replaces the believed place; that is asserted at the
start. **The hunt does not end on sight:** `note_hunt` (carry-trainer `game/game_senses.py` 965-975) sets `intent_done` when the
enemy is in view, which ends the trip and gives the target's draw new random numbers as the fight starts. In 3.0d seeing him
marks only the arrival; the hunt ends when he dies or nothing is believed of him.

**ON HOLD (owner 12-07, W-056): this was a misreading of his words. He forbids a hard override of movement; he did not ask for the movement network's adds to be removed. Not decided; do not build from it.** **A2 (owner 12-07, W-055: nothing takes over or pushes his movement, anywhere).** The movement network's three adds (W-047:
into his memory's input, `legs_door`; the weighted choice, `legs_gate`; the direct layer, `legs_motor`; first repository
`sim/train_duel_rnn.py` 3483, 3495-3506) are multiplied by one factor on the run's schedule: 1 at update 0, 0 at update 25, on
every frame, in contact or not. From update 25 the part adds nothing and is deleted from the network that is saved at the end
(rule 7). The earlier drafts (zero only in contact; a fade back over 2 seconds after sight is lost) are withdrawn. His ways stay
as inputs: the `routes` group (the seconds and the first step to the big items) and the `intention` group (his goal and the way
there), which after A1 hold the way to the enemy's believed place when that is his target. Per network, saved with it: 3.0c's
end as the control plays with the factor at 1.

**A3.** The eight holding-place targets get no odds: their scores are removed before the draw, in the hands' scores, the item
picker's and the slow plan's alike, so the other targets keep their ratios; the slow plan's forecast is taken over the nine kept targets as well, so none of its
weight sits on targets he cannot choose. Their input group stays in the old network's input
row (it is there for the teacher only) and reads as it does today.

## 5. The fixes (card E; decided, W-046)

| Fix | What | Note |
|---|---|---|
| The seven "ways" inputs | Deleted (`game/game_inputs.py` `_in_ways` returns zeros before computing) | Costs the network nothing if the column is constant after scaling; checked before the start |
| Gauntlet ammo | The lone input deleted (W-042) | The same check |
| "Made a noise near a believed enemy" | Uses the enemy's place as old as his reaction time, if W-039's test confirms it uses this frame's | |
| "Enemy has the mega / red armor" | Set when the pickup is seen or heard, if W-039's test confirms it is heard only | |
| Names and dead code | Three inputs that say "own splash included" renamed; `step`'s dead lines deleted | No change to play |
| 54 inputs with unmeasured averages | Measured on 3.0c's end's play | Together with the new inputs' |
| Own settings in every seat | The control and the league's networks play their saved per-player settings (rule 10) | Needed by D and A2 |
| Two maps in one process | Checked: whether the trainer builds more than one game a process, and if so whether play differs | Carry report, section 7 |
| End of run | Rule 21's two comparisons played unasked; the reaper; the pinned interpreter | |

## 6. The item picker is paid for fights (card F)

Read on branch `carry-trainer` (`teacher/train/trainer30.py`) and the first repository's `sim/fight22.py`:
- His pay is booked in parts: items, fight (damage dealt and taken, frags, deaths), win (the judge) (`fight22.py` 19-27, 46-61).
- The item picker's pay is `items + win_scale_items x win` (`trainer30.py` 5617); the fight part is added only through a dial
  that stands at 0 (`h2cpg_`, 4612; `b_hrc`, 5615).
- The target's scores learn only from that pay: with `head2_add` on, the hands' own gradient on the target's choice is taken out
  in full (`c_ = min(1, H2_PG x h2_pg)` = 1; `trainer30.py` 7211-7214).

In 3.0d the dial goes from 0 at update 0 to 1 at update 10 and stays: the item picker's pay is his whole pay.
`h2_choice_warm` (10 in `settings/train30.toml`: the item picker held still for a run's first 10 updates) is 0.
The pay's settings do not change. `BIG_PICK_SEQ` stays: `game/game_step.py` 245 pays it for a big weapon (`kind == "wp"`), the
first, second and third of a life.

## 7. Build notes for B from the review (to be checked at the build)

- Walk is drawn with the body before "the body that will play" is worked out: crouch and walk share the little finger
  (`game/game_keys.py`), so one can block the other.
- A locked finger's "set of choices that would have played the same" becomes a set over the 27 combinations (27 bits); nothing
  that stores it may cut it short. No width bonus on the body (3.0c has none on forward and strafe).
- The new layers: 64 wide for the aim, 32 to 64 for fire (not 128); only the last layer starts at zero, the one before it starts
  as any layer does, or nothing would ever learn.
- Fire reads the drawn steps as degrees / 10 and as a squashed value, so a half-degree tick and a 15-degree flick are both readable.
- `KEY_EVERY` is 1 (the keys are read every frame), so the jump read between readings never happens; asserted.
- `MELD.md` 3.3 follows when this is decided: the student has the same body, aim, fire order, and the teacher's aim and fire odds
  are read with the student's played body.
