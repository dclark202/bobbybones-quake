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

- **B.** 4 the weapon keys he cannot use are masked; 5 no decay on the weapon-key rows; 8 own splash priced at 0.9; 15 the
  pull's floor at 0.1; 16 no decay on the target rows; 17 the rail pad's target lifted once in the start save; 19 a target
  that leads nowhere for the whole round cannot be chosen (with W-138's fix to the item picker's own learning term).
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

**What it is not.** No pay for holding or choosing a weapon, no weapon taken away, no drill, nothing dealt to him, no lesson
on his hands.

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

## Open before this is a card

1. **Rockets and plasma.** For instant weapons the simulator's answer is exact. A rocket needs a shell that deals nothing,
   flown along the lead he would have used. Without it the signal covers rail, lightning, machine gun and shotgun only.
2. **The start's ablation** (3.0d's end with each kept start change on alone, 200 games each): whether the pull's floor, the
   splash price or the thin-line senses cost the lightning aim and the mega. On the owner's word.
3. **The same idea for his other choices** (owner 12-12: "This also seems like a good idea for training strategy choices?"):
   under discussion, not part of this outline.
4. The length, the checks, the hand-set table, the weaknesses, the research check and "What the monitoring session reads":
   written when the above are settled.

## Record

- 2026-12-12: outline written (W-146). Idea decided W-145; the drill rejected W-143; ownership W-142.
