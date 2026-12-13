# 3.0g: the card

**Status: decided with the owner 2026-12-13 (`WORKLOG.csv` W-184, W-186); being built (W-187); not started.** It replaces 3.0f,
whose pilot was stopped at update 38 and lost 13-187 (W-181 to W-183). The owner: "call f = failure, and hope g = good".
Gemini reviews this card (`GEMINI_CARD_REVIEW_PROMPT.md`); the build goes on meanwhile. The design session runs the build and every check, the full-size ones on Linux included, without waiting (the owner, 12-13:
"don't wait for 'my word' for the checks, just do them when it's appropriate"); the start waits for the owner's word. Everything runs on Linux (CachyOS) from here (W-185).

## The aim, in the owner's words

- "We are keeping with the idea of 3.0e - and bringing forward all of the fixes that are non negotiable."
- "LG is the best weapon in the game, by far. But we want him to use at least the main three. The people playing him agree:
  his weapon usage is not conditionally correct."
- "it's not clear/possible to correctly 'pay' for rocket knockback, so the right way to get that signal into him is by letting
  him actually experience each of the three and learn for himself their value."
- "this is basically just freezing a moment, forcing a choice and letting him learn from it."
- "Anything we're paying this way has to be able to 'let the game play out' with the choices made, learn from them, and pay
  accordingly."
- "I've already seen that he *can* learn how to use these weapons fairly easily. It's just a matter of stubbornnness."
- On strafing: he is "pretty good at not walking into rockets. What he's not good at is the type of dodging needed for LG
  fights"; "that's strafe training. It's the right thing to learn."
- On the click weapons: "*bad* players will fire their rockets and rail as soon as the reload is over. A good player will
  pick the right time, and NOT just fire as fast as possible (opponent can easily dodge then because they can time your
  shots really easily)."
- On direct shifts of his chances: "I'm very skeptical of anything you're calling a push"; for the aim of an instant weapon
  it "makes sense ... you're doing some type of quantized gradient descent on the position".

## What 3.0f showed (W-181 to W-184)

- Check at update 20 against 3.0d's end: 13-187. Rail in hand 0.6% to 50% of frames; lightning 37% to 7.6%.
- **Every label that replayed the recorded fight with one thing swapped was wrong in the same way:** the enemy and his own body
  moved as recorded, so nothing reacted to the swapped choice. Read in `game/cf_common.py:335-351`, `cf_weapon.py:395-412`,
  `cf_fire.py:62-96`, `cf_aim.py:242-263`. The rail reloaded free of the enemy's fire; a rocket's knockback did nothing; the
  click trigger was taught to wait for a crossing seen in hindsight (7 to 10 rail shots a minute of 40 possible).
- **The labels were scaled to match the usual pay on every minibatch all run.** The weapon label's multiplier rose from 42 to
  2,462 as his choice settled.
- **The item picker ran to the rail pad** (rail his target 3% to 74% of readings; mega share 9.5% against 78%).
- The aim label for the instant weapons was the one clear gain: lightning's hit rate 43.5% to 57.5% in training, the
  machine gun's 37.3% to 61.4% in the check (Gemini's reading of `u265/check.json`, not re-derived here).
- **The assumption every failed label shared:** a choice can be scored without playing it. Removed in this card.

## From where

**From 3.0d's end**, made 3.0g-shaped: the start save of 3.0f (`data/runs/start_30f_from_30d`, `teacher/train/make_start_30f.py`)
with what this card drops taken out. Nothing of 3.0f's training is carried. The control is 3.0d's end.

## Kept from 3.0f, as built

- The network parts: the side tables and the situation block, the weapon chooser, the every-frame part, the click trigger
  apart from the held trigger, the body keys chosen after the weapon, his own facts read directly (W-172, W-173).
- What the brain keeps of the enemy (his weapons and ammo).
- The one seat runner for the trainer, the checks and the server (W-179).
- The old weapon scores' fade to zero over the first 25 updates (3.0f's card, 3a). See "Weaknesses".
- The aim label for the instant weapons (below).
- 3.0f's own deletions of 3.0e (W-175).

## Dropped from 3.0f (deleted, rule 7)

| What | Why |
|---|---|
| The weapon label by replay (`game/cf_weapon.py`'s label, the ledger built on it) | Replaced by copies |
| The fire label, both halves (`game/cf_fire.py`) | Click fire by copies; the held trigger learns from pay alone |
| The dodge label (`game/cf_dodge.py`) | Taught what he already does; cannot teach strafing against tracking; 45.6% of the game's step. Replaced by strafe copies |
| The freelook label (`game/cf_freelook.py`) | Owner: "I'm fine with it out" |
| The price's direct shift of the item picker (`cf_loss30f.py`'s price term) | It shifted "walk to the pad", which was never played |
| Rockets and plasma in the aim label | Scored against where the enemy walked with no such shell coming |
| The rail-only floor on the item target (`RAIL_FLOOR`) | Owner: "Ok remove it" |
| The usual pay cut to 0.2 (weapon) and 0.15 (aim) | Back to 1 |
| The per-minibatch matching of every label to the usual pay | Only the aim label is left; its rule is below |

## The design

### 1. Copies of the game, played on

At a sampled moment the whole state of one real match is copied into a spare match of the same worker (a "copy slot"). In the
copy one choice of his is given on the first frame. Then he and the enemy play freely, each choosing as they would, for a
fixed number of frames. The copy is then thrown away and its slot freed.

- **The real match is the only thing that continues.** A copy is never copied and never becomes the game.
- **The given choice lasts one frame.** After it only the game's own finger rules apply, as in every game. Nothing holds him
  to it (rule 14, rule 33; the owner: "the choice ... does not need to last 100ms").
- **The same dice.** A copy draws the same random numbers, frame by frame, as the match it was copied from, for the game's
  streams and for both seats' draws.
- **The copy's frames are training play.** Both seats' frames, where the seat is the learner's, go to the learner as any
  frame does: the usual pay, the value output, the aim label. A copy that reaches its last frame is valued there by his
  value output, as a rollout's end is.
- **The update's size does not change.** Copy slots are a share of each worker's matches, so the copies take a share of the
  update's frames.

**The three kinds of moment**

| | Weapon | Click fire | Strafe |
|---|---|---|---|
| Moment | The enemy in his view; his weapon key free | A click weapon in hand that can fire this frame; fire finger free; the enemy in his view | The enemy in his view and the enemy fired an instant weapon at him in the last 0.5 s; strafe finger free |
| Options | Lightning, rail, rockets | Fire, does not fire | Strafe left, none, right |
| Copies | One for each main weapon that is not in his hand | One: the option he did not play | Two: the options he did not play |
| Length | 3.0 s (120 frames) | 1.5 s (60 frames) | 1.0 s (40 frames) |

- **Only lightning, rail and rockets are ever given.** Whatever he holds (the machine gun, shotgun, plasma, grenades), the
  copies are of the main three (the owner: "mg should never be forced").
- **A main weapon he does not own** is put in his hands in its copy as if picked up from its pad, with the pad's ammo, and
  stays his in that copy (the owner: "yes, for the three main weapons"). Such a copy measures what the weapon is worth to him
  (section 3) and is training play. It takes no part in the credit for his weapon key, which can only press what he owns.
- **Click weapons:** rockets, rail, shotgun, grenades (the click trigger's four).
- A real match has at most one moment's copies alive at a time. No moment is sampled in the last 1 s of a rollout; a copy
  still running at the rollout's last frame ends there.

### 2. How a given choice is credited

On the first frame the choice was given, not drawn by him. So:

- Each option played from a moment (the real match's and each copy's) has a value: the pay collected over the copy's length
  plus his value output at its end, discounted as the trainer discounts.
- At the real match's frame of the moment, the output concerned (weapon key, fire, strafe) gets one term: each played option's
  chance moves by its chance times (its value less the average of the played options' values under his own chances). It is
  in the usual pay's own units and scaled as the usual pay's advantage is. No multiplier.
- The usual pay's own term on that output is left out on that frame of the real match and on the given frame of each copy.
  Every other output on those frames, and every later frame, is ordinary.
- Bounded as every added term (`PRINCIPLES.md` 6): the term stops on a frame once his chance of the played option has
  moved past the PPO clip; capped at 3 times the usual pay's push on the same output; a readout from the first update.

This is pay for options that were really played. It is not a label from a formula.

### 3. The price, as an input only

"What would each main weapon he lacks have been worth in his recent fights" stays a fact he is shown; nothing shifts the item
picker with it. The every-frame part learns to predict, from what he senses, each main weapon's value at a moment less his
best owned weapon's; its lesson is the copies' results at the sampled moments. The item picker's input is that prediction's
fading average, zero for a weapon he owns, as built. Whether to walk to a pad is decided by the usual pay.

### 4. The aim label, instant weapons only

As built (`game/cf_aim.py`): on a frame with a clear line, every turn and pitch he could have made is run through a copy of
his hand, and scored by whether a shot 50 ms later would hit the enemy where he truly was then. The enemy sees him 100 ms
late, so the enemy's place does not depend on the mouse move. Weapons: lightning, rail, machine guns, shotgun, gauntlet.

This is the one direct shift of his chances left. Its bounds:

- **Its multiplier may only fall.** Measured over a whole update after one warm update; set so its push starts level with the
  usual pay's on turn and pitch; re-measured every update and lowered if the level calls for less, never raised.
- **A budget on turn and on pitch.** Once an output has moved, within an update, twice as far as its 90th-percentile update
  in 3.0d, the aim label stops on it until the next update. The usual pay carries on.
- **Its push on his memory is capped** at half the usual pay's push on his memory.
- **Decay on the aim part's shared layers** (their output grew from 0.17 to 25.8 in the pilot, Gemini's figure).
- The side part's own lesson is clipped apart from the main step limit (it was inside it: `ppo_epoch30.py:47-52`).

### 5. Everything else is the usual pay

The held trigger (lightning, machine guns, plasma), rocket and plasma aim, the item picker, when to stop firing: no label.
More of the update is fight frames with the weapons he neglects; that is the lever.

## What was measured before, and why this is not that (W-162)

On 12-12 "fight or leave" was played both ways from 903 moments with four sets of dice each, from an exact copy of the game.
The dice moved the outcome more than the choice (signal against noise 0.34 to 0.39 raw, 0.09 to 0.14 with the noise's share
removed; all four sets of dice agreed on the sign at 20 to 24% of moments). It was judged not steady enough to teach from.

- **That test asked whether one moment's answer can be trusted as a label.** Here no moment's answer is trusted. The term in
  section 2 is pay: right on average, noisy each time, like every frame's usual pay. It needs many moments, not steady ones.
- **The main gain does not depend on the comparison at all:** the copies' frames are fights with the rail and rockets in his
  hand, learnt from by ordinary pay.
- **It does bear on strafe and click fire.** One frame's choice moves the next second less than a two-second forced target
  did. Their term will be weaker than the weapon's. See the hand-set table.
- The copy there was a deep copy of a one-match game, 52 s a moment. The copy here is one match's rows inside the worker's own
  game.

## Before the start

- **The copy is exact:** a copy given his real choice, with the same dice, plays out as the real match did, frame for frame,
  on every map.
- **Each kind of copy does what its name says** (rule 8): the given weapon is in his hand after the game's switch time; the
  fire leaves or does not; the strafe key is the given one on that frame; an unowned weapon arrives with the pad's ammo; he
  is free from the next frame.
- **A save without the new per-player names plays as before** ("off = identical"), and 3.0d's end converted is the control.
- **The start check:** 200 games against 3.0d's end on the start save, level.
- **Rule 20:** the "off = identical" replay, the start script's dry run, two updates at full size.
- **Linux, owed since the move (W-185):** the test sweep and the rest of `tests.names` (the 2 of 920 toxicity ranges
  explained); the two updates at full size read for steps a second and memory beside 3.0f's on Windows; the 200-game check.
- **Measured in a small run before the start:** worker time per frame with copies on; the share of copy slots idle; for each
  kind, how far copies of different options differ against repeat copies of one option.

The design session runs each when the build is ready for it and the machine is free, one heavy job at a time. The start is
the owner's.

## The run

Length and checks as 3.0f's unless the owner says otherwise at the go: 100 updates or 12 hours. Checks against 3.0d's end:
100 games at updates 5 and 10, 200 games every 20 updates (rule 21).

## What it should show

| In the checks' real game against 3.0d's end | 3.0d's end | Wanted |
|---|---|---|
| Record | level | not under 40% at any check (rule 18) |
| Lightning in hand beyond its reach, owning rail or rockets | 72% of far frames | falling |
| Rail in hand at far range; rail shots a minute owning it | 0.6% of frames; 0.19 | rising |
| Rockets and rail share of frags | 7.2%, 0.0% | rising |
| Owning each of the three, loaded | rail 11.3% | rising |
| Lightning's hit rate | 43.8% | rising (the aim label) |
| Damage taken a second with the enemy's lightning on him | to be read at the start check | falling (strafe) |
| Mega and red armour share | 78%, 53% | holding |

## Hand-set or assumed, and what would show each wrong

| Value | Set to | Shown wrong if |
|---|---|---|
| Copy lengths | 3.0 s, 1.5 s, 1.0 s | The options' values in a kind differ no more than repeat copies of one option, at any length tried in the small run |
| Copy slots' share of a worker's matches | One third | Check records fall while the copies' own numbers look right: the real game is starved |
| Copy frames by kind | Weapon one half, click fire one quarter, strafe one quarter | A kind's term stays under its alarm line all run |
| No moment in a rollout's last 1 s | 1 s | Idle copy slots above a quarter |
| "Under fire" for a strafe moment | An instant shot at him in the last 0.5 s | Strafe moments too few to fill their share |
| The credit term's cap | 3 times the usual pay's push | Capped on most minibatches |
| The aim label's budget | Twice 3.0d's 90th-percentile move on turn and on pitch | Hit on most updates |
| The cap on memory | Half the usual pay's push | The aim label's readout shows it capped all run and lightning's hit rate does not rise |
| The old weapon scores' fade | 1 to 0 over updates 0 to 25 (3.0f's) | His weapon choice turns erratic as the fade ends: the chooser has not learnt in time |
| An unowned weapon arrives with the pad's ammo | As a pickup | (assumed) |
| Copies switching back | Free play | Over half of weapon copies leave the given weapon within 1 s: the copies teach nothing |

## Weaknesses, unasked

- **Strafe and click fire may be too faint.** One frame's choice against a second of dice. W-162 is the evidence. The small
  run measures it; if faint, their copies are still fight frames but their term teaches little.
- **He learns to beat his own play.** The enemy in a copy is his own network or a league save. Timing a click shot matters
  only if the enemy learns to dodge on timing; strafing matters as his own tracking improves.
- **A weapon's value is at his present skill with it.** Rockets score poorly until his rocket play improves, and rocket aim
  now has no label.
- **The fade of the old weapon scores was decided for a stronger weapon signal** than the copies give. It may outrun the
  chooser's learning.
- **"All three most of the time" has lost its direct pull** with the price's shift deleted.
- **The copy must be exact, and the game has many parts.** A part of a match's state missed in the copy makes the copies
  play a slightly different game. The "exact" test is the guard.
- **His value output reads only what he senses.** A copy's end is valued by it, not by a critic that sees the truth
  (that critic is the meld's).
- **Cost.** Not measured. The dodge label's 45.6% of the game's step is given back.

## Research check

- Branching a simulator from saved states with common random numbers to score the actions not taken is the "vine" procedure
  of the TRPO paper (Schulman et al., 2015). Cited from memory; Gemini is asked to check it and what is published about its
  noise.
- W-162 in this repository (above).
- `docs/design/PRINCIPLES.md` 7 is rewritten with this card: the truth is used by playing the choice out, and by replay only
  where nothing can react inside the replay's time.

## Departures from `PRINCIPLES.md`

- **6.1 (starts at exactly zero):** the credit term of section 2 and the copies' frames act from the first update; they add
  no new part to the network. The start save plays as 3.0d's end.
- **6.2:** the credit term has the clip and the cap, and no multiplier of its own.
- **7:** rewritten, as above.

## What the monitoring session reads

Per update, under `d30g` in `metrics.jsonl`:
- per kind: moments sampled, copies played, share of copy slots idle, mean values of the options, the term's push against
  the usual pay's, capped share;
- weapon copies that left the given weapon within 1 s;
- weapon in hand by distance; owning each of the three loaded; rail and rocket shots a minute owning them; hit rates;
- lightning ticks a second with the enemy in view and in reach; share of time owning lightning with no cells;
- damage taken a second with the enemy's lightning on him;
- the aim label: multiplier, budget hits on turn and on pitch, capped share on memory;
- the item picker's target shares and its largest raw score (3.0f's alarm).

## Record

`WORKLOG.csv` W-183 (the pilot's review), W-184 (the decisions, in the owner's words), W-186 (this card), W-187 (the build).
The build plan: `BUILD.md` beside this file.
