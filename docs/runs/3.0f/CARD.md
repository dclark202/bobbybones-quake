# 3.0f: the card (outline)

**Status: an outline, not a card for a go.** Written 2026-12-12 on the owner's word ("Write this idea up in 3.0f with the
other kept things from 3.0e ... Let's mull on this for a bit before moving beyond the initial card outlining"). Nothing here is
built. The open points at the end are decided before it becomes a card (rule 19).

## The aim, in the owner's words

- 12-12: "the point here is to encourage weapon diversity, but I also think *some* of that diversity will only be rewarded
  properly through strategy. Still, he should be using rail more than he is. I would like to at least see better lg + rockets
  use before we go to the meld, and the weapon choice being part of the aim and fire mechanism is a must."
- 12-12: "Let's get the aim+fire mechanism 'pre trained' here to be closer to what we want to see in the meld; even if it's not
  'perfect' it needs to be better than it is."
- 12-12: "Good players own all three weapons *most* of the time."
- 12-12, on the idea below: "We have to use the fact the we create the truth AND can calculate the actual pay even for choices
  he did not make. I think this seems like the right idea, because with the current pay he gets put into a positive
  reinforcement loop using the LG. This in theory should break that."

## What 3.0e showed (W-139, W-142, W-143)

- 3.0e took lightning away in half his games and cut its damage pay, then gave both back. Rockets rose to 32% of his frags
  while lightning was held back and fell to 9.5% within 40 updates of the real game (3.0d's end 7.2%). Rail stayed under 1%.
  Every check lost to 3.0d's end: 41-159, 45-155, 44-156, 41-159, 54-146, 58-142.
- He does not hold the weapons: in the end check a loaded rail 7.2% of the time, rockets 40.2%, lightning 71.1%.
- His hand is not what stops the rail. The run's own counter, windows of 1.5 s with the enemy in sight while he owned the rail
  (update 120): his crosshair crossed the enemy with a clear line in 380 of 531 windows at 500 to 768 units and 124 of 263 at
  768 to 1,200; one rail hit a window would have dealt 30,400 and 9,920 points against the 9,642 and 1,922 he dealt with what
  he held. The counter assumes a shot on the right frame.
- The assumption every attempt shared: that weapon use is a habit to be shifted by what is available or paid. Under today's
  pay only the weapon in his hand ever earns, so lightning is reinforced and the others are never judged.

## From where

**From 3.0d's end** (owner 12-12: "It starts from 3.0d - 3.0e failed"), converted as 3.0e's start was. Nothing of 3.0e's
training is carried.

## Dropped from 3.0e

- **Change 1, the games without lightning and plasma** ("weapon nulling").
- **Change 2, lightning's damage pay at 0.25.**
- **Change 3, his saves kept as fixed opponents that never take lightning or plasma.** It exists only as part of change 1.
  This is the design session's reading of "weapon nulling"; say if it should stay.
- With them, 3.0e's clock. Their code is deleted, not left at a neutral value (rule 7).

## Kept from 3.0e, unchanged

Every other change of 3.0e's card (`docs/runs/3.0e/CARD.md`), by its number there:

- **B.** 4 the weapon keys he cannot use are masked; 5 no decay on the weapon-key rows; 8 own splash priced at 0.9; 16 no
  decay on the target rows; 19 a target that leads nowhere for the whole round cannot be chosen (with W-138's fix to the item
  picker's own learning term).
- **Back to 3.0d's** (owner 12-12: "if these didn't move anything I'm fine keeping them as they were in 3.0d"): 15 the pull's
  floor, 0.01 again; 17 the rail pad's lift, not made. The lift left the rail pad at 3% of his target readings; the floor came
  with his target "the enemy" falling from 11.8% to 6.5% at update 0.
- **C.** 6 and 7 the rocket and lead inputs whenever he owns a loaded launcher; 9 and 10 the thin-line shots and senses;
  11 to 14 the eleven new inputs (reach, believed stack, seconds until each weapon could fire, "a hit would kill", the view's
  final turn, "nearest lightning gun: exists").
- **18. The weapon row:** the order body keys, weapon key, turn and pitch, fire; the row of fixed and live facts of the weapon
  that will be in hand; the per-weapon final layers of the aim and the trigger; the predicted aim point for every instant
  weapon; the trigger told where the crosshair will be after this frame's turn.

## New: what every weapon would have dealt

**In plain words.** The simulator makes the truth. On every frame it can work out not only what the weapon in his hand did,
but what each other weapon would have done from the same place with the same crosshair. That is used in two ways: to teach
his weapon choice, and to tell him.

1. **The simulator's answer, for every weapon, on every frame.** For each weapon: the damage it would have dealt the enemy
   over the next 1.5 s (the rail's reload) had it been the one in his hand, fired as he could have fired it: when it is ready
   and his crosshair first crosses, then waiting out its reload. Not on the best frame of the window. The existing counter
   (`game/game_pay_combat.py` `_rw_frame`, the rail only, one perfect hit a window) is where this starts.
2. **It teaches the weapon choice.** For the weapons he owns: the difference between what another weapon would have dealt and
   what the one he held dealt is the learning signal of the weapon key, and of nothing else. Holding the rail where lightning
   would have dealt more is charged the same way. It is not added to his pay: his aim, his trigger, his movement and his
   targets learn from the damage he really deals, as now.
3. **He is told.** A small part beside his memory learns to predict each weapon's number from his own fair inputs, trained on
   the simulator's answer (the brain's kind of learning, rule 11). Its estimates for the weapons he owns are inputs to the
   weapon key, beside the weapon row.
4. **The price of not owning a weapon.** The same estimate for a weapon he does not own, averaged over his recent fights, is
   an input to his item choice: what that weapon would have been worth to him. Nothing pays him for a pickup and no target is
   lifted.
5. **The trigger.** "A shot with this weapon now would hit", estimated the same way for every weapon, goes into the weapon
   row for the trigger, so a weapon's trigger does not depend on the few frames it is in his hand.

6. **The same for the trigger's choice: fire or hold** (owner 12-12: "Let's do the weapon choice and fire choice"). On every
   frame the simulator knows what the other choice would have done: a shot not taken that would have hit, a shot taken that
   missed and cost the reload. The difference is the learning signal of the fire output for the weapon in hand, and of nothing
   else. For an instant weapon it is exact and costs one trace. It is what teaches the rail's trigger to wait for the crosshair:
   in 3.0e's end check he fired the rail with the crosshair off the point on 51% of shots.
7. **The weapon choice moves into the aim and fire mechanism** (owner 12-12: "the weapon choice being part of the aim and fire
   mechanism is a must"). In 3.0e's build it is not: the weapon key is drawn from his memory alone, and only then do the aim and
   the trigger read the row of the weapon that was chosen. In 3.0f the weapon key is chosen by a part that reads the rows of
   every weapon he owns, side by side, with each one's estimate from point 3, then the aim and the trigger follow as now.

**What it is not.** No pay for holding or choosing a weapon, no weapon taken away, no drill, nothing dealt to him, no lesson
on his hands.

## Decided 12-12 (W-148)

- **Click fire and hold fire are two triggers** (owner: "'click fire' is for single shot weapons like rail, rockets, sg. 'hold
  fire' is for lg, mg and plasma. We should try distinguishing those"). Hold weapons (lightning, the machine guns, plasma) keep
  the fire score 3.0d learnt: beam on or off. Click weapons (rail, rockets, shotgun, grenades) get a trigger of their own: its
  own score, not an add on the shared one; asked only on a frame the weapon can fire, masked otherwise; at the start it answers
  as 3.0d's fire score does. Each is scored against the choice not made (point 6) in its own terms.
- **Regularization** (owner: "Add the need for regularization because it seems that that was also a problem"). Every new or
  per-weapon layer pays the part's size cost: the per-weapon aim and trigger layers on the frames their weapon is in his hand
  (so the rail's layer is not shrunk while the rail is in the bag), the click trigger, and the weapon chooser. In the checks,
  beside the win rate: the share of frames at full turn speed and the view's jitter with lightning in hand, each against
  3.0d's end, as alarm lines.
- **The rocket and lead inputs go back to "launcher in hand"** as 3.0d learnt them (changes 6 and 7 are rewired, not kept as
  built). The off-hand rocket facts reach him through the rocket's weapon row. Owner: "As long as 'rockets' can be chosen from
  the game state in the way discussed before, it seems that the aim inputs for them can be hidden until the weapon is rocket. I
  think in general this *shouldn't* be the case though, so let's think about this more": see the discussion list, point 6.
- **The start is proven by a check, not an ablation:** with the three start changes above undone or rewired, the start save
  plays 200 games against 3.0d's end before the run; it must be level.

## Decided 12-12, second round (W-149)

- **The counterfactual is weapon-conditional** (owner: "It should be weapon conditional yes"): each weapon is scored at its own
  aim point, with his present aiming error carried over to it. Assumed: he would aim the other weapon as well as this one.
- **He chooses; the answer teaches** (owner: "A"): the chooser's scores are his odds and the simulator's difference moves them.
  Fallback if he still leaves the rail in the bag: the choice made from the estimates directly.
- **The usual pay still acts on the weapon choice, at a small share,** so the new signal leads (owner: "yes").
- **The weapon is drawn first and the body keys read its row** (owner: "yes, I move differently depending on my weapon"). The
  order becomes: weapon, body keys, turn and pitch, fire.
- **Accepted:** an off-hand weapon's aim layer does not train; rockets' hit rate is watched (owner: "ok, this is just something
  we accept").
- **Changing weapon often is not a fault** (owner: "there's no problem at all with changing weapons 28 times a minute"). No
  line in this card treats the number of switches as an alarm.

## The network as it is, read from the code for this card (12-12)

- **His memory:** 907 inputs through an encoder and an attention part into one recurrent memory of 512
  (`teacher/torch_policy.py` `Policy.step`). The weapon rows are not among its inputs.
- **All 13 outputs from one layer on that memory** (`self.pi`, 512 to 145), among them the weapon key (10 values: "no press"
  and the nine weapons) and fire (2 values).
- **The item picker's own weapon scores exist and are frozen at zero** (`teacher/train/setup_heads30.py`, `wfreeze`), so the
  weapon key is that one layer's answer and nothing else. It never reads a weapon row.
- **The movement-and-aim part** (`teacher/train/move_aim.py`) adds to the body keys from the memory; to turn and pitch from
  the memory, the keys that will play and the row of the weapon that will be in his hand; to the fire score from the same
  plus the facts after the turn. Each per-weapon layer learns only on frames its weapon is in his hand.
- **The order in a frame:** body keys, weapon key, turn and pitch, fire (`play_scores`). The body keys are drawn before the
  weapon and do not read a row.
- **The game on a weapon key** (`game/game_hand.py`): the weapon in hand changes at once; it cannot fire for 0.425 s after the
  last reload ends; each switch costs 0.02 of pay (`SWITCH_COST`); the weapon output has an entropy bonus at weight 0.5.
- **The learner** credits every output of a frame with the same advantage; nothing scores the weapon output on its own.

## What the idea needs, part by part (for discussion: the list the owner answers is in W-148)

1. **The simulator.** For every seat, frame and weapon: what it would have dealt (point 1), for instant weapons by a trace,
   for rockets, plasma and grenades by a shell that deals nothing. For the weapon in hand: what the other fire choice would
   have done. Stored per frame beside the weapon rows.
2. **The weapon chooser** in the movement-and-aim part: one small network, the same for every weapon, reading his memory and
   that weapon's row, giving one score a weapon. Added to the old weapon key's scores (zero at the start).
3. **Its learning signal:** the simulator's difference, for every owned weapon on every frame, not only the one he drew.
4. **Every owned weapon's row stored for the learner** (today only the played one), and read by the checks and the server
   through the same function.
5. **The click trigger** (above).
6. **The price of a weapon he does not own,** into the item picker's inputs, starting at zero.
7. **The body keys** do not know the weapon chosen this frame; **his memory** does not see the rows. Whether either must
   change is on the list.
8. **The weapon output's entropy bonus and the switch cost** were set for a choice learnt by trial; both are on the list.

## Stretch: fight or leave, by playing both out

Owner 12-12: "write the fight or leave as a stretch item now, i think some experimentation to see how well it actually works
would be warranted."

- **The idea.** The weapon and the trigger are scored exactly because the other option changes nothing else. "Fight or leave"
  changes the whole game after it, so the simulator has to copy the game at the moment of the choice and play both options
  forward for a few seconds, he and the enemy each choosing as they would, and compare what each branch paid.
- **As an experiment first, not part of the run's pass mark:** a measurement on saved games. How much do the two branches differ,
  how much does the answer move when the same branch is played again with other dice, how many seconds forward are needed, and
  what does it cost in play per decision. Only if the answer is steady is it used as a learning signal.
- **What it would feed if it works:** the choice of "the enemy" as his target against leaving. Item and position choices stay
  with the meld's design, where the head makes them.

## What it should show (levels to be set with the owner)

- Share of time he owns each of lightning, rockets and rail, and all three at once, per map, against "all three most of the
  time" (3.0e's end: 71%, 40%, 7%).
- Rail shots a minute while owning it, in the real game (3.0e's end 0.2 in training, 0.65 in the check).
- Lightning in hand beyond its reach while owning rail or rockets (3.0e's end 52%; 3.0d's end 71%).
- Rocket and rail share of frags against 3.0d's end, and that it holds, since nothing is faded back.
- His lightning hit rate and his record against 3.0d's end: 3.0e paid six points of hit rate at its start and never passed 29%.

## What would show it wrong

- The estimate is accurate and he still leaves the rail in the bag at range: the weapon key is not learning from the signal,
  and the choice has to be made from the estimates directly.
- The estimate is poor: a weapon's worth cannot be told from his fair inputs, or the timing of the shot matters more than the
  counter suggests.
- Ownership does not move: knowing the price is not enough, and holding weapons is strategy for the meld.
- He loses to 3.0d's end from the start again: one of the kept start changes costs him, which the start's ablation would name.

## From Gemini's post mortem of 3.0e (`docs/runs/3.0e/GEMINI_POSTMORTEM.md`, read 12-12): to settle, not decided

Gemini recommends no 3.0f and going straight to the meld. The owner disagrees (12-12). Its findings that bear on this outline,
with what the design session has checked:

- **The start shock came from a kept change.** Changes 6 and 7 switched the 30 rocket and lead inputs on whenever he owns a
  launcher. In 3.0d those inputs were zero unless the launcher was in his hand, and the network had learnt to read them as
  "rockets in hand: lead the target". Live while he held lightning, they told his aim to lead. Checked in the code: the gating
  is as Gemini says (`game/game_inputs_belief.py`). Not checked: that this is what cost the six points; the start's ablation
  would say. 3.0f starts from 3.0d's end again, so it would take the same shock. **If it holds, the fix keeps the idea and
  changes the wiring:** the off-hand rocket facts reach him only through the weapon rows and new inputs that start at zero,
  and the 30 old inputs go back to "in hand only".
- **The pull's floor at 0.1 and the rail pad's lift** are named as pulling him off the mega, the red armor and the enemy from
  update 0 (his target "the enemy" 11.8% before, 6.5% after two updates). Both are kept changes; the ablation decides.
- **The per-weapon layers with no size cost drifted.** Gemini reports lightning's own aim layer at 5.3, his full-speed turns
  from 38.9% to 47.1% of frames and lightning's view jitter from 3.07 to 3.78. Not checked by the design session. The owner
  raised the same concern on 12-12; the design session answered that lightning's turn spread had not grown. Gemini's point that
  a size cost charged only on the weapon in hand would never have shrunk the rail's layer is right, so the cost can come back
  on the per-weapon layers without the harm it was removed for.
- **The rail's trigger is an add on top of a shared fire score** that says "fire" whenever an enemy is in view, learnt on
  lightning. A small add learnt on few frames cannot hold the shot back. Point 6 above is aimed at this; whether the trigger
  also needs to be its own score per weapon is open.
- **A quarter of his rounds already start from a recorded moment** (`PRO_START_P = 0.25`). The design session told the owner on
  12-12 it had found no such setting; that was wrong. Gemini proposes choosing those moments so a balanced share begin with
  two or three weapons held, under the real game's rules. It fits the ownership aim and deals nothing.
- **The fixed opponents without lightning** left every lightning pad free for him and he learnt to rush them. Dropped here.
- **Lightning's pay cut made fighting cost more than it paid** and taught his target choice to avoid the enemy. Dropped here.
- **What 3.0f cannot reach,** in Gemini's view and the owner's: movement that walks him into the open, an aim output that
  sways about 2.5 degrees, no cover. Those are the meld's. This run's part is the weapon and the trigger choice.

## Open before this is a card

1. **Rockets and plasma.** For instant weapons the simulator's answer is exact, for the weapon choice and for fire or hold. A
   rocket needs a shell that deals nothing, flown along the lead he would have used. Without it both signals cover rail,
   lightning, machine gun and shotgun only.
2. **The start's ablation** (3.0d's end with each kept start change on alone, 200 games each): whether the pull's floor, the
   splash price or the thin-line senses cost the lightning aim and the mega. On the owner's word.
3. **The points from Gemini's post mortem above:** the rocket inputs' wiring, the pull's floor, the rail pad's lift, a size
   cost on the per-weapon layers, the trigger as its own score, the recorded starts' mix.
4. The length, the checks, the hand-set table, the weaknesses, the research check and "What the monitoring session reads":
   written when the above are settled.

## Record

- 2026-12-12: outline written (W-146); fire or hold, the weapon choice inside the mechanism, the stretch item and Gemini's
  post mortem added (W-147); W-149's decisions; the decisions of 12-12, the network as read, and the parts the idea needs (W-148). Idea decided W-145; the drill rejected W-143; ownership W-142.
