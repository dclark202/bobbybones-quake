# 3.0f: the card

**Status: decided; built, not started (owner's go to build 12-12, W-164; built 12-12 to 12-13, W-165 to W-177).** Decided 2026-12-12
(`WORKLOG.csv` W-142 to W-164). The build plan is `docs/runs/3.0f/BUILD.md` (its ANSWERS first); how to start it: `START.md`. Rule 20's
three tests and the 200-game start check wait for the owner's word. Once it is built Gemini reviews the code against this card (owner:
"once it's built we'll have gemini review the CODE and make sure it aligns with the card").

## The aim, in the owner's words

- "the point here is to encourage weapon diversity, but I also think *some* of that diversity will only be rewarded properly
  through strategy. Still, he should be using rail more than he is. I would like to at least see better lg + rockets use before
  we go to the meld, and the weapon choice being part of the aim and fire mechanism is a must."
- "Let's get the aim+fire mechanism 'pre trained' here to be closer to what we want to see in the meld; even if it's not
  'perfect' it needs to be better than it is."
- "Good players own all three weapons *most* of the time."
- "We have to use the fact the we create the truth AND can calculate the actual pay even for choices he did not make. I think
  this seems like the right idea, because with the current pay he gets put into a positive reinforcement loop using the LG.
  This in theory should break that."
- On 3.0e: "3.0e showed basically nothing from what I'm getting, because we didn't 'permit' it to work to begin with."
- On how to build it: "In general any of these ideas that can be made 'meld like' are the right designs to make."
- On the focus: "I really want to focus on rail, rocket and lg for now."
- On every new signal: "I think anything needs to have regularization, I want no risk of these factors blowing up."
- On the rail: "let's 'free up' the rail because he's learned to hate it so much. Leave the other weapons be."

## What 3.0e showed (W-139; `docs/runs/3.0e/CARD.md`)

- It took lightning away in half his games and cut its damage pay, then gave both back. Rockets rose to 32% of his frags while
  lightning was held back and fell to 9.5% within 40 updates of the real game (3.0d's end 7.2%). Rail stayed under 1%. Every
  check lost to 3.0d's end: 41-159, 45-155, 44-156, 41-159, 54-146, 58-142.
- **The weapon choice could not see a weapon.** Read from the code: the weapon key is one layer on his memory; his memory's
  inputs hold no weapon row; the row was read only by the aim and the trigger, after the weapon was already chosen. At update
  80 he held rockets 29% of the time up close, 30% at middle range and 31% far: a preference that ignores distance.
- **Nothing judged the weapon choice by itself.** Every output of a frame gets the same credit, and only the weapon in his hand
  ever earns. Lightning is reinforced; the others are never judged.
- **He does not hold the weapons.** In the end check: a loaded rail 7.2% of the time, rockets 40.2%, lightning 71.1%.
- **His hand is not what stops the rail.** In windows of 1.5 s with the enemy in sight while he owned the rail (update 120),
  his crosshair crossed the enemy with a clear line in 380 of 531 windows at 500 to 768 units and 124 of 263 at 768 to 1,200.
  One rail hit a window would have dealt 30,400 and 9,920 points against the 9,642 and 1,922 he dealt. That counter assumes a
  shot on the right frame; his real rail hit rate in training was 36% at 500 to 800 and 22% beyond.
- **The start itself cost him.** After two updates he lost 35-165 to 3.0d's end and his lightning hit rate was 36.1% against
  43.6%. Three start changes are the suspects (below) and none is kept as built.
- **The assumption every earlier attempt shared:** that weapon use is a habit to be shifted by what is available or paid for a
  while. An aim drill was also proposed and rejected (owner: "aim drills have been used before and did nothing").

## From where

**From 3.0d's end** (owner: "It starts from 3.0d - 3.0e failed"). Nothing of 3.0e's training is carried.

## Dropped from 3.0e

| 3.0e's change | Why |
|---|---|
| 1. Games without lightning and plasma | The effect left with them |
| 2. Lightning's damage pay at 0.25 | The same; it also made fighting cost more than it paid |
| 3. His saves kept as fixed opponents without lightning | Part of 1; they left every lightning pad free for him |
| 15. The pull's floor at 0.1 | Back to 3.0d's 0.01. It came with his target "the enemy" falling from 11.8% to 6.5% at update 0. The rail target alone gets a looser floor, section 3e |
| 17. The rail pad's target lifted in the start save | Not made. The rail pad stayed at 3% of his target readings |
| 6 and 7 as built: the 30 rocket and lead inputs live whenever he owns a launcher | Back to "launcher in hand", section 1 |

Their code is deleted, not left at a neutral value (rule 7). So is the weapon-change charge that was already multiplied by 0
(section 3g). The list of files and names is in `BUILD.md`.

## Kept from 3.0e, unchanged

- 4: a weapon key he cannot use is masked. 19: a target that leads nowhere for the whole round is masked, with the fix to the
  item picker's own learning term.
- 5 and 16: no decay on the weapon-key rows and the target rows.
- 8: his own splash priced at 0.9.
- 9 and 10: the thin-line shots and senses.
- 11 to 14: the eleven new inputs (reach, believed stack, seconds until each weapon could fire, "a hit would kill", the view's
  final turn, "nearest lightning gun: exists"). The input list stays 3.0e's (list 30e, 918 inputs).
- 18: the weapon rows (`game/weapon_rows.py`); the aim and the trigger read the row of the weapon in his hand through their
  hidden layers and a final layer per weapon; the predicted aim point for every instant weapon; the trigger told where the
  crosshair will be after this frame's turn.

## The design

**In plain words.** The simulator makes the truth. On every frame it works out not only what he did, but what each other choice
would have done from the same place: every weapon, firing or holding, every step of his aim, every way his fingers could move his
body for the next tenth of a second. Those answers teach the choices that pay by trial cannot (the weapon, the trigger, the aim,
the dodge, the item he goes for). His network still makes every choice, from what his senses give him; the truth is used only
to judge. The facts each choice turns on are given to the part that makes it directly, as tables built the way the meld's
network will read them. Every new signal is held in bounds by one rule (section 2i).

**What this is not.** No pay for holding or choosing a weapon, no weapon taken away, no drill, nothing dealt to him, no lesson
on his hands, no target lifted, no easing of the old movement part by hand. The counterfactual answers are learning signals for
one choice each; none is added to his pay.

### 1. The tables and the situation block

**Built "meld like"** (owner: "any of these ideas that can be made 'meld like' are the right designs to make"). The simulator
hands out his nine weapon rows, the enemy's nine weapon rows, the enemy block and his own block as structured tables in the form
the meld's network will read: `docs/design/TABLES.md` sections 4 and 5, each cell a value and a "known" flag beside it. With the
brain's beliefs and the every-frame part's answers beside them they are **the situation block**. They are stored once beside the
frame, not flattened into some 500 new columns of the old input list (flattened, they would be stored twice, and widening the
first layer by zero columns changes how its sums are rounded, so the start save would not draw what 3.0d's end draws).

**How the teacher reads them.** A small side part reads the tables, one shared layer over the rows of a kind. Its output starts
at exactly zero. It is added to the memory's input, and each part of the aim and fire mechanism (the weapon chooser, the body
keys, the aim, both triggers) reads it through a layer of its own that starts at zero; so do the item picker and the fight lever
(the part that adds to the score of "the enemy" as his target, `teacher/fightnet.py`) for the facts that bear on their choices.
No part depends on his memory to pass a fact along (owner: "we need the GRU memory, but asking it to do *everything* in terms of
forcing him to use the right things is optimistic. So, let's audit for other places where we can nudge the GRU memory with the
'right' output being also directly fed in"). Every part reads the whole block (decided W-158). At the start every new weight is
zero and the start save plays as 3.0d's end apart from the differences named under "Before the start". What is built in `game/`
carries into 3.1 unchanged; the side part in `teacher/` leaves with the teacher.

**His nine weapon rows** (`game/weapon_rows.py`, kept from 3.0e, item 18). He should always know what each weapon could do
(owner on hiding them: "in general this *shouldn't* be the case"). Changed: the aim point, the expected damage of a hit, "a hit
would kill" and the own-splash risk are worked out for a weapon he does **not** own too; ownership is one column ("owned"). Today
they are made only for owned weapons (`game/weapon_rows.py:260` the rocket and plasma lead, `:274` the grenade arc, `:302` the
shotgun's damage, `:318` and `:329` the own splash, `:296` the rocket's floor point). The rocket's floor point is made off-hand by a
helper of its own (today it is made only inside the rocket inputs' group, `game/game_inputs_belief.py`, which runs only for the
seats `rocket_ready` allows, `:9-15`).

**The 30 rocket and lead inputs go back to "launcher in hand",** as 3.0d learnt them. In 3.0d they were zero unless the launcher
was in his hand, and the network read them as "rockets in hand: lead the target, aim at the floor". 3.0e made them live whenever
he owned a launcher, about 60% of a game while he held lightning. The off-hand rocket facts reach him through the rocket's row,
which carries no old meaning.

**The enemy's nine weapon rows** (owner: "All facts about the weapons should be able to be referenced against the 'weapon
knowledge' facts that we talked about before"). Built from the same table as his own rows: the weapon's fixed facts (damage a hit,
seconds between shots, reach, instant or a shell, splash), then the live facts from the enemy's side:
- believed in his possession, and believed ammo (the brain's, section 4);
- in his hand as last seen or heard, and how old that is;
- **his own distance against that weapon's reach**, so "my rail reaches him; his lightning does not reach me; he has a rail too"
  is three numbers from one table;
- **that weapon's hit would kill me** (his own stack by the game's armor rule);
- **the enemy is reloading**, on the row of the weapon of the enemy's last shot: wired from the input that already holds it
  exactly (`game/inputs_groups.py:172-175`, `_in_enemy_shots`: the seconds of that weapon's reload left after the shot he saw or
  heard), not learnt;
- **the enemy is changing weapon**, a seen fact: the switch seen in view, with the switch time left. **It is latched only when the
  enemy was in view on this frame and the one before and the weapon seen differs between the two, within the same enemy life**
  (Gemini's G-05: an enemy who reappears from behind a wall holding another weapon has not been seen changing it).

**The enemy's weapon record is kept only from what he could know:** what he saw in view, a shot he saw or heard, the hum of a
rail or lightning gun within 500 units (`HUM_RANGE`, `game/game_base2_pay.py:230`); with its age; cleared at the enemy's
death as he knows it. Never the game's every-frame record: `_sm_note` (`game/game_senses_sight.py:182-203`) keeps the enemy's
weapon every frame whether he is in view or not, and today's inputs are fair only because they multiply it by "in view"
(`game/inputs_groups.py:108-115`).

**The enemy block** (owner: "The enemy's state needs to feed into weapon choice ... enemy weapon in hands <--- crucial ... The
idea being that your weapon choice is sort of a rock paper scissors game with the opponent. I think this is a missing piece").
One block, the same beside every weapon's row, every fact as his own senses give it (seen with his sight delay, or believed):
- the enemy's health, his armor and his total stack (owner: "armor and health apart AND total stack why not");
- his believed distance, and his speed: toward or away, and across the view;
- seen now, and how long since he was **seen** (today's clock is reset by hearing too, `game/game_senses.py:131`; this one counts
  sight only);
- the enemy firing, as seen or heard; the height between them and which is higher; **the enemy in the air** (as the existing
  input has it, `game/inputs_groups.py:119`); which way the enemy faces him (list 30d's "enemy facing", columns 215 and 216).

**His own block:** his health, armor and stack; **cover within a step**: the four cover flags that exist ("cover: in cover",
"step left", "step right", "step back", list 30d columns 879 to 882). And, from the direct-input audit (Gemini's G-09, decided
W-163), the facts each choosing part turns on that reach it today only through his memory, each with the part it is for (every
part still reads the whole block):
- **for the aim:** his hand's own state, the eight numbers the game's hand keeps (`game/game_hand.py` `HandState.NAMES`: the
  hand's velocity and the view's velocity, each left-right and up-down; the wait after a reversal; the turn's direction; the
  mouse pad's place; the pad being lifted), without which the aim cannot damp the hand's carry-over; the slide (list 30d columns
  896 to 902: how the enemy and he move across his view); the chosen way's next step (365 to 367);
- **for the body keys:** the hitscan dodge facts (789 to 795: the enemy's aim passing him sideways and up or down, his crossing of
  the enemy's line of fire, the enemy's lightning on him); his own velocity and "on the ground" (0 to 3); the sixteen close-wall
  rays (863 to 878); the floor drops (16 to 23) and the lava or slime around him (308 to 323); the chosen way's next step (365 to
  366); the nearest enemy shell, the seconds until it passes and on which side;
- **for the triggers:** his ammo for this weapon; how far the crosshair will be from the aim point after the turn, as a share of
  the enemy box's half width (continuous, beside today's 0-or-1 "on the point after the turn"); the fire finger's state (892:
  time until free; 895: fire held);
- **for the item picker and the fight lever:** the travel time to the mega, the red armor, the rocket launcher, the railgun, the
  lightning gun and the two yellow armors (list 30d's "routes", 290 to 296: the item picker reads none of them today, its 68 input
  columns read only the chosen target's travel time, 364), and his belief of the seconds until each of the seven is back (made
  from his "taken how long ago" belief and the item's respawn time; the yellow armors' timers are 816 to 819).

**The brain's beliefs in the block** (section 4): he is coming for me, going for the mega, going for the red armor; he is
shooting at me; he has me in view while I cannot see him; who dies first within 5 s of a contact, the damage each way, and the
margin; the race for the mega and the red armor; the enemy out of ammo, or nearly, for the weapon in his hand; where he will next
appear (its direction) and where he will be in half a second (from which: his distance when a switch completes against each
weapon's reach).

**The every-frame part's answers in the block** (section 3d): what each of his weapons would deal from here, and "a shot now
would hit", per weapon. And the item prices (3e) and the stack he was short by (2g).

**Who reads what most** (the audit, owner: "yes to all"):
- **the aim:** the bearing to where the enemy is believed to be, and to where he will next appear (aiming before he shows), with
  the hand's state and the slide above;
- **the body keys:** the nearest enemy shell, the hitscan dodge facts, the walls and the floor around him; inside or outside the
  enemy's reach, and the enemy reloading (back off, or push while he cannot fire);
- **the triggers:** his ammo left for this weapon, the error after the turn against the box;
- **the item choice and the fight lever:** the travel times and the believed seconds until each item is back; who reaches the mega
  and the red armor first (the brain's race readout, which the item picker already reads among the 42 numbers of the brain's
  "what comes next" readout, `teacher/ahead.py`); who dies first and by how much, the damage each way, the predicted margin.

### 2. The counterfactuals

Each is worked out by the simulator from its truth, for every seat, and is a learning signal for one choice only. None draws from
the game's random numbers (so the game plays to the bit as it would without them): where the game draws a number (the machine
gun's spread, `game/game_weapons.py:481-490`; the reload's spread after a slow shot, `:341-344`), the counterfactual works it out
without a draw.

**2a. What every weapon would have dealt** (the weapon's counterfactual). For every frame and each of the nine weapons: the
damage it would have dealt the enemy over the next 1.5 s (the rail's reload) had it been in his hand.
- **At its own aim point** (owner: "It should be weapon conditional"). His crosshair is placed for the weapon in his hand; a
  rocket aims ahead of the enemy and at the floor where lightning aims at the body. So each weapon is scored at its own aim point
  (its row's), with his present aiming error carried over to it. **Rockets are judged at the better of two:** the body lead point
  and the floor point (the row's lead point is the body's, `game/weapon_rows.py:269`; a miss of a few degrees at the body flies on,
  at the floor it still splashes).
- **Fired as he could have fired it:** when that weapon is ready and **his seen crosshair** crosses its aim point (what he
  perceives, with his sight delay and error), then waiting out its reload. Each such shot is then traced against the truth. Not on
  the best frame of the window, and not when the true box is crossed: when his seen crosshair was on the point, a shot hit the true
  box on 77.9% of frames, 62.7% at 768 to 1,200 units and 47.9% beyond (W-130). **The floor point's crossing** (Gemini's G-10: the
  floor point is a point, not a box): his seen view's line meets the ground within 30 units of the floor point (a quarter of the
  rocket's splash radius, 120; at least 63 points of splash on a clear floor).
- **Ready as the game makes it ready:** the weapon in his hand when its reload is over; a weapon not in his hand after the real
  lock, the last shot's reload plus the switch's 0.425 s (`game/game_hand.py:468`).
- **Instant weapons** (rail, lightning, machine guns, shotgun, gauntlet) by the game's own trace; the machine guns' spread worked
  out over its cone without a draw. **Projectiles** (rockets, plasma, grenades) by a shell that deals nothing, flown by the game's
  own flight code. A shell launched inside the window is flown to its end, so a second rocket is not cut off by the window's edge.
  **Shells are shared** (G-10): the windows open on one frame overlap (60 of them at once), and a shell launched on frame t at a
  weapon's aim point is flown once and its result counted in every open window that fires it on t.
- **It stops at the enemy's death:** the damage is capped at his stack, and a faster kill scores better than a slower one of the
  same damage (an 80-point rail that kills now beats lightning's 180 over 1.5 s against an enemy with 70): a lethal kill earns
  `30 x (1 - seconds to the kill / 1.5)` points more (Gemini's value).
- **His own splash is subtracted at 0.9** (the price kept from 3.0e, item 8).
- **A label after the fact:** a frame's answer is finished 1.5 s later (and when its shells land), so it is stored when it is
  finished; the last 1.5 s of a rollout (60 of its 384 frames, `settings/train30.toml:166`) carries none. The existing rail counter
  (`game/game_pay_combat.py` `_rw_frame`) is where the code starts; its trigger on the true box (`:211-218`) is not kept.

**2b. Fire or hold** (the trigger's counterfactual), for the weapon in his hand:
- **A click weapon** (rail, rockets, shotgun, grenades), judged on a frame it can fire: "fire now" against "the first crossing if
  he waits", within the weapon's reload; own splash subtracted at 0.9 on both sides. So holding past a graze for a center hit a
  moment later scores, and a missed shot that cost the reload scores below holding.
- **A beam** (lightning, machine guns, plasma), judged over the fire finger's hold (4 frames, `FIRE_HOLD`,
  `settings/game.toml:111`), **only on frames the fire finger is free** (its 4-frame hold over: `game/game_keys.py:115`; on a
  locked frame the drawn fire changes nothing): the damage of firing for those frames against not firing, with a price per missed
  shot so a miss is not free (the ticks fall every 2 to 4 frames, `W_REFIRE`, `game/game_base1_const.py:91`, so one frame alone
  often scores nothing either way). The price is 0.05 of the weapon's damage a hit (lightning 0.30 points a missed tick, machine
  gun 0.25, heavy machine gun 0.40, plasma 1.00), so firing pays above a 4.8% chance of a hit on every beam; doubled when his ammo
  for it is under 15% of a full load, so the ammo he is given counts (Gemini's values). **Plasma's own splash** is subtracted at 0.9
  here too (its ball's splash reaches 20 units, `P_RADIUS`, `game/game_base1_const.py:97`).

**2c. The aim** (owner: "we're basically doing a mini gradient descent problem on the aim and fire network? I like this"; "Let's
do it. This is a fantastic idea"; the form below decided W-163: "looks good, this is a good catch"). On a frame with a clear line
to the enemy:
- **Judged over the three frames the hand takes to settle,** not the frame alone. The hand smooths the mouse
  (`game/game_hand.py` `hand_turn`: `MOUSE_SMOOTH` 0.75 a frame for a step over one bin, then the hand's 4 Hz bandwidth stage,
  `hand_band`), and an instant shot leaves at the frame's first substep (8 of 25 ms, `first_share`): on the frame itself only
  about 4% of a commanded turn moves the shot (0.32 x 0.47 x 0.25; Gemini's G-01). Judged on one frame, every frame more than about
  4 degrees off would give no answer at all, and a frame 1 to 2 degrees off would teach a 60-degree slam. So each step is run
  through his real hand for three frames (75 ms) and judged where the view settles against **where the enemy truly is then**.
- **Turn and pitch are judged together:** every pair of the 61 turn steps and 35 pitch steps (2,135), so a pitch that misses does
  not make every turn step score nothing. Each output is moved toward its steps by the pair's answer weighted by the other output's
  odds.
- **"Closer is better" when nothing hits:** a small term, `-0.1 x min(the settled error / 15 degrees, 1)` (Gemini's value), so a
  frame far off still says which way to turn.
- **Each step is judged with the same hand noise he actually drew that frame,** so the answer is about his choice, not his luck.
- **Instant weapons** by whether the shot from the settled view hits the enemy's true box. **Rockets and plasma are in** (decided
  W-163, in place of W-159's "left out"): judged against **the true meeting point in hindsight** (where the enemy truly was when a
  shell fired from the settled view would have reached him), and for rockets also the floor point under it, the better of the two;
  one line check from the eye to the point, not a shell flown (2,135 shells a frame would be too many). **Grenades stay out.**
- **A click weapon is judged on a frame it can fire, and through the last 0.25 s of its reload** (10 frames), so the crosshair is
  on the enemy when the reload ends; between shots before that the usual pay steers the view.
- On these frames the counterfactual leads and the usual pay keeps a share of 0.15 (Gemini's value; 1.0 elsewhere).
- **Full-speed turns and view jitter are alarm lines only,** no new penalty (owner: "these are just alarms right? I would expect
  the gradient descent on the aim should somewhat correct this").

**2d. The view with no enemy in view** ("freelook"; owner: "looking where you are running is not so much needed. the only thing
that really dictates where you look is strafe jumping which has a certain pull on the mouse movement that is necessary. We need
'freelook' when moving to keep him focused on areas that matter most - where the enemy is likely to emerge from, etc."; the
design: "good, I approve"; the four fixes: W-163). On frames without the enemy in view, his turn and pitch steps are judged by the
simulator's truth of where the enemy next appears:
- **Where he appears is defined by a clear line in any direction** (the first frame within 2 s on which a line from his eye to the
  enemy is clear, whatever way he faces, with no death or round's end in between), not by "in view": in-view needs the enemy in
  his 55-degree cone (`game/game_senses.py:111`), so a frame spent staring at a wall would never be judged, and those are the
  frames that most need it.
- **The step's own settled angle is credited,** never his later turns as he made them (Gemini's G-04: crediting the later turns
  would punish a step whenever he snapped onto the enemy afterwards anyway). The step is run three frames through his hand, as in
  2c, and its settled view is scored against the direction, at the appearance, from where his eye is then to the enemy.
- **Weighted toward the last half second:** a frame's weight falls as `exp(-(seconds to the appearance) / 0.5)`; at 1.8 s he is
  two rooms away, at 0.3 s he is clearing the doorway.
- **The turn is not judged while he is in the air and fast** (off the ground at over 330 units a second); the pitch is. Mid-air
  his view's angle to his velocity is what strafe jumping runs on (`game/engine/q3/bg_pmove.c` `PM_AirMove`), and a pull toward a
  doorway would cost him speed.
- **A form that keeps two peaks:** each step is scored by a bell of 25 degrees around the direction of the appearance, and the
  odds are moved toward the steps' expected score, so two doorways 100 degrees apart give two peaks, not a pull to the wall between
  them.
- The usual pay keeps its share, so the mouse's pull in strafe jumping is still learnt; the freelook term's weight is 0.15
  (Gemini's value). Like 2a it is a label finished after the fact.

**On every other frame** (the enemy in view with a grenade launcher in hand; a click weapon between shots before the last 0.25 s
of its reload) the usual pay alone steers the view.

**2e. The dodge** (decided W-163, W-164: in 3.0f; Gemini had placed it in the meld). On a **threat frame** (the enemy in his view,
or one of the enemy's shells within about 0.3 s of reaching him), every combination of the body keys his fingers could play this
frame (forward or back, strafe, jump or crouch, through the game's own finger rule, `game/keys_will_play.py`) is run forward four
frames (the fingers' 100 ms hold) by the game's own movement code, against the real shots and shells of those four frames. The
enemy sees him 100 ms late (`REACT_MS = 100`, `settings/game.toml:93`), so the enemy's shots in those frames do not depend on what
he does in them: they are fixed, and the answer is near exact. Each combination gets the damage he would have taken, plus 0.9 x
his own splash; his body keys' odds move toward the cheaper. It is a label finished four frames after the fact.

**How it meets the old movement part.** The teacher's movement network adds to his key scores through a gate read from his
memory: for each of the six outputs it guides (forward or back, strafe, jump or crouch, turn, walk, zoom), `legs_gate(z)` (a layer
from his memory, 512 to 6) times the movement network's own log-odds of that output's values (floored at -10), plus `legs_motor`
(a layer on the movement network's hidden state, 256 to 74) placed on the same outputs (`teacher/torch_policy.py:444-461`,
`teacher/legs_unify.py:160-176`). `docs/design/MELD.md` records that this add measures 39.5 in contact at 3.0d's end. Read for this
card: that number is `legs_add_contact` (`checks/d30_readouts.py:126-138`, contact `:79`): on frames he is alive and has seen the
enemy within 2 s, the length of the whole added vector over his 145 scores (the gate's part and the motor layer's together, every
guided output, the turn's 61 values included), averaged; 35.4 to 43.2 by map and seat in 3.0d's end comparison
(`docs/runs/3.0d/end_compare/30c_game/check.json` and `own_hands/check.json`). The dodge signal's gradient on the body keys' scores reaches the gate's three
rows for those keys (`legs_gate`, which reads his memory, so it can tell a threat frame), the motor layer's rows for them, and the
movement network itself (its branch is under the gradient, `NO_SW`); so he can learn to close the gate when shots are coming.
**No easing by hand on threat frames.** The readout, from update 1: that add on threat frames, the body keys' part and the whole;
shown wrong if it does not fall while the dodge signal is strong.

**2f. The missing weapon, and its price** (owner: "Good players own all three weapons *most* of the time"; "By 'penalizing' him
for not having or using the rail at distance, he *should* learn how to use it right?"; "let's press this further and fully
utilize the counterfactual idea"; the scope: "I really want to focus on rail, rocket and lg for now"). On every frame with the
enemy in view, for each weapon **he lacks** (he does not own it, or owns it with no ammo): how much more it would have dealt than
his best usable one, or zero. That is **the price of a missing weapon.** It is used twice:
- as an input to his item choice (section 3e), read from the every-frame part's estimates, never the simulator's truth;
- as a learning signal for his item choice, **only on the rocket launcher, railgun and lightning gun targets** (targets 3, 4 and
  5 of his 17; the teacher's targets that live are nine: none, the mega, the red armor, the rocket launcher, the railgun, the
  lightning gun, the two yellow armors and "the enemy", `game/game_base1_aim.py:42`; the eight holding places are masked; ammo
  boxes and the shotgun, grenade, plasma and heavy machine gun pads have no target in the teacher, they are rows of 3.1), **and
  only when the pad could have been reached before the enemy took it** (in hindsight: up, or back, when he would have arrived by
  his route's time, and not taken by the enemy before that). Re-taking a weapon he owns with no ammo refills it (+10 slugs for
  the rail), so the weapon's pad carries the ammo's price. Weight 0.25, the price counted in units of 5 damage points (Gemini's
  value).

**2g. The stack he was short by** (owner: "I think this is a great idea ... This kind of learning is exactly what I keep sort of
forgetting we can do. let's try to exploit it more"; scope W-163: it teaches nothing in 3.0f). At a fight's end the simulator
knows the margin: the stack the winner had left, by the game's armor rule (the least damage that kills: health plus armor, or
about health / 0.34 while the armor lasts, `game/inputs_weapon_choice.py` `would_kill`, `ARMOR_ABSORB` 0.66). A fading average of
the stack he was short by in fights he lost is **an input** to his item choice and the fight lever and **a line of the ledger**
(2h). It is not a learning signal in 3.0f (Gemini's G-03: he already chooses items on 90.3% of his target readings, and every lost
fight would only push him further from "the enemy").

**2h. The fight ledger,** a readout, never a signal (Gemini's G-08). **One definition of a fight:** it opens on a frame either
sees the other with a clear line or damage is dealt either way, and closes on a death or after 3 s of neither. For each fight he
lost or failed to finish: the margin (the enemy's lethal stack left at his death or at the fight's close, by the game's armor
rule); the stack gap at the fight's start and the damage taken against dealt; beside them, four sums kept apart, each counted once
(each frame's 1.5 s answer divided by its 60 frames, so the units are damage points): damage lost to the wrong weapon (2a), to
shots not taken or wasted (2b), to the aim (2c), to a weapon he did not own (2f). They overlap (a missed rail can be both the aim
and the trigger), so they are shown side by side and never said to add up to the margin. The counterfactual for lifting the mouse
is left to the meld.

**2i. One bounding rule for every new signal** (owner: "I think anything needs to have regularization, I want no risk of these
factors blowing up"). It holds for the weapon (2a), fire or hold (2b), the aim (2c), freelook (2d), the dodge (2e) and the weapon
price (2f):
1. **Its own clipped step, taken out of the joint ratio.** Each signal is a term of its own in the learner, not a factor in the
   one ratio of the 13 outputs (`teacher/train/ppo_epoch30.py:75` sums every output's log-chance into the ratio of `:106`), and
   its step on the outputs it trains is clipped, so one update cannot move them far.
2. **A cap on how hard it may push,** compared with the usual pay's push on the same output: the signal's push (its gradient on
   those outputs' scores) is scaled down wherever it would exceed a hand-set multiple of the usual pay's. Values: none proposed
   (Gemini set the signals' scales, not caps; its arithmetic puts the weapon signal at about 5 times the usual pay's share in sight).
3. **Every part it trains pays a size cost or a decay** (3f).
4. **A readout from update 1:** each signal's push (the size of its gradient on the outputs it trains) beside the usual pay's on
   the same outputs, with an alarm line.

| Signal | Outputs it trains | Its scale | Cap against the usual pay |
|---|---|---|---|
| Weapon (2a) | The chooser's weapon scores | Damage in units of 25 points (Gemini) | None proposed |
| Fire or hold (2b) | The click trigger; the hold trigger | Damage points, the miss price above | None proposed |
| Aim (2c) | Turn and pitch | One expected lightning hit (6 points), or a hit's chance, weighs 0.5 (Gemini) | None proposed |
| Freelook (2d) | Turn and pitch | 0.15 (Gemini) | None proposed |
| Dodge (2e) | Forward or back, strafe, jump or crouch | None proposed | None proposed |
| Weapon price (2f) | The rocket, rail and lightning targets | 0.25, in units of 5 points (Gemini) | None proposed |

**What the counterfactuals do not carry.** 2a counts the damage he deals, which depends on where the enemy is and how he moves, so
the enemy's state shapes it; of the damage he takes it counts his own splash and the fire a quick kill stops. 2e counts the damage
he takes over a tenth of a second. Neither counts the knockback and flinch his hits put on the enemy, his movement changing with
the weapon (section 3b), or what the enemy's weapon does to him over the next seconds; those reach the choice through the usual
pay's share and the situation block.

### 3. The network parts

**3a. The weapon chooser, inside the aim and fire part.** One small network, the same for every weapon, reads his memory, that
weapon's row and the situation block, and gives one score per weapon. It starts at zero, so the start save chooses as 3.0d's end.
- Because the same network scores every weapon, what it learns about reach against distance for lightning holds for the rail.
- **"Press nothing" and the held weapon's key are one action** (the game plays both as "keep the weapon", `game/game_keys.py:84`
  and `:155-158`, and the old layer gives "press nothing" a score of +3.30 against -0.50 for the rail's key, 3.0d's end
  `pi.bias`). So the chooser's score for the held weapon goes onto both; its score for each other owned weapon onto that weapon's
  key.
- **The old layer's weapon scores fade out over the first 25 updates** (decided W-163, closing "frozen or faded"): its share of
  the weapon key's scores goes from 1 at the start to 0 at update 25, in a straight line. Kept for good, its +3.80 lean toward
  keeping the weapon over the rail and its learnt dislike of the rail would stay a second scorer beside the chooser, a choice left
  as a sum of parts trained apart (rule 15). The item picker's own weapon scores stay frozen at zero and unused.
- **He chooses; the answer teaches** (owner: "A"). The chooser's scores are his odds; the weapon counterfactual (2a) moves them.
  It learns by the all-action form: on frames the weapon finger is free (a weapon key can be pressed: 4 frames after the last
  press, `game/game_keys.py:86`), every owned weapon is weighted by its chance of being played (for the held weapon, "press
  nothing" plus its key), and the chooser raises the expected damage of the choice: the sum over his weapons of that chance times
  what the weapon would have dealt, in units of 25 points.
- **The usual pay still acts on the weapon choice:** a fifth of it (0.2) on frames where a shot could land (some weapon's
  counterfactual above zero), all of it (1.0) otherwise, so out of combat he still learns to draw a weapon before a fight.
- **Fallback, not built:** if he still leaves the rail in the bag, the choice is made from the estimates directly.

**3b. The order in a frame: weapon, body keys, turn and pitch, fire** (owner: "I move differently depending on my weapon"). The
weapon is scored first; the body keys' add reads the row of the weapon that will be in his hand, through weights that start at
zero. The 13 outputs are still drawn in today's order (`teacher/train/draw30.py`: every output drawn in index order); the body
keys are then re-scored with the weapon known and redrawn by the same coupling fire already uses (`fire_couple`,
`teacher/train/draw30.py:88`: the first draw is kept wherever the new odds allow), so at zero weights no random number changes at
the start. The same order is the meld's (`docs/design/HANDS.md` section 4, `docs/design/MELD.md`; W-160).

**3c. Two triggers: click and hold** (owner: "'click fire' is for single shot weapons like rail, rockets, sg. 'hold fire' is for
lg, mg and plasma").
- **Hold** (lightning, the machine guns, plasma): the fire score 3.0d learnt, with the per-weapon add. Beam on or off.
- **Click** (rail, rockets, shotgun, grenades): a trigger of its own that **replaces** the old fire scores on a click weapon's
  frames (the old scores keep training on the hold weapons only). It starts as an exact copy of 3.0d's fire scores (the same layers'
  weights, in the same order), so it answers as 3.0d's does, to the bit.
- **The click trigger is asked only on a frame the weapon can fire, by the game's own test** (the frame the shot would leave:
  `game/game_weapons.py:324` lowers the reload before `:328` tests it, so a test read from the row's "seconds until it could fire"
  would miss the first ready frame). On a click weapon's frames that cannot fire, the fire key is forced off, so the fire finger's
  4-frame hold (`game/game_keys.py:115`) never locks the ready frame; **those frames are left out of the learner** (the fire output
  counts nowhere on them), so nothing teaches "never fire" from a frame he had no choice on. This changes play at update 0 and is
  named in the start check.
- Each learns from the fire-or-hold counterfactual (2b) in its own terms. In 3.0e's end check he fired the rail with the crosshair
  off the point on 51% of shots, because its trigger was a small add on a "fire" score learnt on lightning.

**3d. The every-frame part.** "What each of his own weapons would deal from here" and "a shot now would hit", per weapon, are
worked out by a small part that runs every frame (40 a second) on his brain's belief, his weapon rows and the enemy block, cut
from the brain's own learning (its gradient does not reach the brain). It is trained on the simulator's counterfactual (2a). It is
not a readout of the brain, which ticks 5 times a second (`teacher/belief.py`: a tick every 8 frames) and does not read the weapon
rows; his crosshair moves too much in 0.2 s. The chooser and the price of a missing weapon read this part, never the truth.

**3e. The item choice's prices.** The price of each missing weapon (2f) and the stack he was short by (2g) are inputs to the
item picker and the fight lever, each through a weight that starts at zero.
- **The price is a fading average, the last minute counting most:** it is added to on frames with the enemy in view and faded on
  every alive frame, so "a minute" is a minute of play (faded only in view, the enemy being in view on 17.6% of frames in 3.0d,
  it would be some four minutes). Carried through his deaths, reset at a game's start.
- **The input is zero for a weapon he has with ammo, and for a weapon the map does not have** ("lacks" as in 2f: not owned, or
  owned with no ammo).
- Nothing pays him for a pickup and no target is lifted.
- **The pull's floor is loosened for the rail target only, while the rail's price is above zero** (owner: "let's 'free up' the
  rail because he's learned to hate it so much. Leave the other weapons be"). The slow plan pulls his target scores by
  `pull_g x log(max(the plan's odds, floor))` (`teacher/head2_train.py:20-27`; `pull_g` 2.0 in 3.0d's end): at the floor 0.01 a
  target the plan never picks is pushed down 9.21; at 0.05, 5.99. The rail target's floor is 0.05 (Gemini's value) on frames his
  rail price input is above zero; every other target, and the rail's when its price is zero, keep 0.01. At update 0 the price input
  is zero (its weights start at zero), so the start plays as 3.0d's end.
- **The item picker is not held at the start.** The trainer's `h2_choice_warm` is 0 in the run's file, as in 3.0d's and 3.0e's
  (`docs/runs/3.0e/run.toml:24`; even at 10 it would never act: the trainer counts updates from the start save's 245,
  `teacher/train/ppo_loss30.py:195`).

**3f. The size costs and decays** (owner: "Add the need for regularization because it seems that that was also a problem"; and
the bounding rule, 2i). In 3.0e the per-weapon layers paid no size cost and grew all run.
- **The click trigger:** a size cost pulls it toward where it **started** (3.0d's fire score), weight 0.01; toward zero it would
  fire at random.
- **The chooser:** no size cost on its scores; plain weight decay on its weights, 0.01.
- **The aim:** its size cost about ten times today's, not 96 times (decided W-163; Gemini's G-02): the shared aim's add, centred
  (each of turn and pitch less its own mean, since a shift of every bin changes no odds), at `0.001 x` the sum of its 96 squares.
  Today it is `0.01 x` the mean over the 96 (`teacher/train/move_aim.py:204`); "as strong per step as fire's" would have made it
  96 times stronger, four times the whole policy-gradient loss at 3.0d's own size (`d30.move_aim_rms.aim` 0.170, `ppo.pg` -0.0066
  at update 100), and frozen the aim.
- **The per-weapon layers** (aim and trigger): weight decay 0.01 in proportion to the frames their weapon is in his hand, so the
  rail's layer is not shrunk while the rail is in the bag, and every weapon pays the same per frame held; no size cost on their
  adds.
- **The body keys' weight on the row:** the part's size cost, as today (0.01).
- **The side part, the every-frame part, the item picker's and the fight lever's new input layers:** weight decay 0.01.
- **Every other part a new signal's gradient reaches pays one too** (2i, point 3); which parts those are is `BUILD.md`'s
  question 3.

**3g. The randomness bonus on the weapon output: cut from 0.5 to 0.02** (owner: "The counterfactual is a better way of handling
the bonus idea"; the floor: W-160). The bonus (`ent_heads`, `settings/train30.toml:143`, the weapon's 0.5) paid him to stay
undecided between weapons so he would try them. With every weapon scored on every frame he need not try one to learn about it in
a fight. It is not cut to zero: out of combat the counterfactual says nothing, and he must still try drawing a weapon before a
fight. **No charge for a weapon change exists:** the 0.02 charge in the code is multiplied by a weight that is 0
(`game/game_pay.py:42`, `COST_FIRE_W = 0.0` in `settings/game.toml:204`), as is the fire button's 0.003
(`game/game_weapons.py:347-349`); those dead terms are deleted (rule 7). The only cost of a change is the game's 0.425 s. Changing
weapon often is not a fault (owner: "there's no problem at all with changing weapons 28 times a minute").

**Accepted** (owner: "this is just something we accept"): a weapon's own aim layer learns only while it is in his hand. The aim
counterfactual (2c) judges the weapon in his hand only.

### 4. What the brain keeps of the enemy

The teacher's brain is trained on the simulator's truth and ticks 5 times a second. Its readouts are cut from the game's losses
(`teacher/train/ppo_loss30.py:102` stops the update if a game loss reaches the brain). The sweep (owner: "do a quick sweep for any
additional missed brain readouts") read `teacher/track.py`, `track_z.py`, `ahead.py`, `control.py`, `tracker.py` and
`docs/design/BRAIN.md` section 5.

**What exists, and is wired into the situation block, not rebuilt:**
- `teacher/track.py`: the enemy's place and velocity with spreads; his stack as one band of health and armor together (the
  total); **the weapon in his hand; which of six weapons he owns** (rocket, rail, lightning, plasma, grenade, shotgun).
- `teacher/tracker.py` (inside the item picker, `head2.trk`, trained by `teacher/train/aux_track30.py`): **the enemy's health and
  his armor apart** (each as three quantiles, 0.1, 0.5 and 0.9), **who dies first in a fight now** (`fo_win`, `fo_lose`: from the
  simulator's fight labels, 5 s late), I die and he dies within 5 and 10 s, contact within 2 and 5 s, "in control". **The fight
  lever already reads all 18 of these** (`teacher/fightnet.py:47-60`, `raw_lever`); the hands do not.
- `teacher/ahead.py`: his place in 1, 2 and 4 s (`HORIZ`, `:25`), **what he is going for** (over all his targets: from it "he is
  coming for me, he is going for the mega, he is going for the red armor"), **when** he next appears (four bands of time, `APPEAR`,
  `:27`: no direction), the race for the mega and the red armor. **The item picker already reads all 42 of these** (its "ahead"
  part, 3.0d's save: `head2.widths.ahead = 42`). The hands' flat inputs of the places in 1, 2 and 4 s (list 30d columns 820 to
  831) turn the yaw into radians twice (`SPEC.md`, the finding on "where the brain expects the enemy"); the block reads the brain's
  own numbers, never those columns.
- `teacher/track_z.py` and `control.py`: the zone he is in, his speed and direction; "in control".

**New readouts** (owner: "the brain absolutely should be keeping track of enemy weapons in possession and their ammo"; "he is
chasing me, he is shooting at me ... he is going for mega/red armor"; "yes, add those three"; the last two W-163):
- **The enemy's weapons, all nine, and his ammo for each:** the six-weapon readout widened, from what he has seen and heard (the
  enemy holding, firing or taking a weapon; shots counted; the enemy's deaths). **Kept only as far as it can be known:** ammo
  boxes make no sound (`game/game_step.py:242-243`: a pickup is heard only for the mega, the armors and weapons) and a weapon
  change makes none (`game/game_hand.py:464-468`), so out of view both are rough beliefs. Accepted (W-160).
- **He is shooting at me:** his shots seen or heard, with "turned toward me" and the damage being taken.
- **The enemy has him in view, and is turned toward him,** while he cannot see the enemy: within 15 degrees of the enemy's view
  line to his body (Gemini's value). With the enemy's reach it says whether he is under fire he cannot answer.
- **The damage each way within 5 s of a contact,** beside the existing "who dies first". It is the long-run side of the weapon
  choice that the 1.5 s counterfactual cannot see.
- **The margin, predicted at a fight's start:** the stack the winner will have left (2g). It is the fact "fight or leave" turns on.
- **The enemy out of ammo, or nearly, for the weapon in his hand** (from the ammo belief).
- **Where he will next appear:** the direction from him to the enemy's next appearance (forward, left, up) and the chance it comes
  within 2 s, trained on the same truth as freelook (2d: the first clear line in any direction). The aim reads it (aiming before
  he shows); without it the block had no bearing to give.
- **His place in half a second** (`ahead.py` has 1, 2 and 4 s only): from it, where he will be when a switch completes, against
  each weapon's reach.

**Not brain readouts** (they need every frame or are exact already): the enemy reloading (wired, section 1), a seen weapon change
(a seen fact, section 1), what each of his weapons would deal and "a shot now would hit" (the every-frame part, 3d).

**Left for later, written down so it is not lost:**
- **A weapon inferred from a pad he finds empty that he did not take** (owner: "it fits the idea of the game log that we have
  for 3.1, so I think we can leave it to there, unless it's an easy fit for now"). Not built as a rule here. Part of it comes
  without building: the brain's readout of the enemy's weapons is trained on the truth and already reads which pads he has seen up
  or gone, so it can learn the inference where his inputs carry it. The full form belongs to 3.1's game log.
- **The enemy's competency with each weapon** (owner: "later we could add something like 'enemy competency with this weapon' per
  each slot, this is imprinting on the enemy behavior like I wanted to do. It could be learned through the course of a game").
  One more live fact in each enemy row: how well this enemy has used that weapon so far in this game. The enemy rows are where it
  goes.

## The stretch item: fight or leave, by playing both out

Owner: "write the fight or leave as a stretch item now, i think some experimentation to see how well it actually works would
be warranted."

- The weapon and the trigger can be scored exactly because the other choice changes nothing else. "Fight or leave" changes the
  whole game after it, so the simulator has to copy the game at the moment of the choice and play both options forward for a few
  seconds, he and the enemy each choosing as they would.
- **A measurement first, on saved games, not part of this run's pass mark.** It must pass four gates before it is used:
  1. **The same dice in both branches,** and the answer steady when the pair is played again with other dice (the difference
     between the branches larger than its spread across dice, and its sign the same in most replays);
  2. **The answer steady across 4 to 6 s** when each branch's end is valued by the critic, not by the raw damage of the seconds
     played (raw damage over a few seconds counts the parting hits of leaving and not the item reached later);
  3. **The "leave" branch really leaving:** in most branched moments it ends farther from the enemy or out of his sight, not routed
     through his room;
  4. **Its cost** in rollout time, measured.
- Used as a learning signal only if it passes. It would feed the choice of "the enemy" as his target against leaving. Item and
  position choices stay with the meld.
- **Measured, and not in 3.0f** (`WORKLOG.csv` W-162, W-168): 903 moments x 4 seed sets on the ten maps, 3.0d's end against itself
  from an exact copy of the game: the difference between the branches against its spread across dice was 0.36 to 0.38 raw and 0.09 to
  0.14 with the noise's share removed (signal against noise about 0.11: the dice move the outcome more than the choice); all four seed
  sets agreed on the sign at 20 to 24% of moments; its cost 6 to 12 times the rollout's own play. To be tried again in the meld, with the
  critic that sees the truth judging each branch's end; the exact game copy (`tests/branch/`) is kept for it.

## What the build must also do

The build plan, stage by stage, with every file, array and test: `docs/runs/3.0f/BUILD.md`. Among it:
- **The network loads beside 3.0d's control and league files.** Today the layouts are values of the Python module, one set per
  process (`teacher/torch_policy.py:140`), and a second save with other layouts is refused (`teacher/policy_check.py:55-63`); the
  save format knows the input lists "30d" and "30e" only (`teacher/train/save30.py:19`) and the movement-and-aim part versions 1
  and 2 (`teacher/train/move_aim.py:85`). The checks load 3.0f beside 3.0d's end, and the learner loads 3.0d saves as league
  opponents: layouts are kept per network, not per process.
- **One seat runner for the trainer, the checks and the server** (rule 9). The price's state (3e, carried through deaths, reset at
  a game's start), the every-frame part (3d) and the situation block's teacher-side parts run in one place that the trainer's
  rollout, the checks (`checks/torch_seats.py`, which traces the network's step) and the server (`server/seat.py`, which runs the
  frame's phases and `observe()` itself and starts a game at `new_game`, `:257`) all call. The exact numbers fed to the network are
  stored in the rollout, so the learner's log-chances match the played ones (the check in `teacher/train/ppo_prep30.py`); the
  item picker's inputs at its 48 ticks a rollout are stored in half precision for the same reason (Gemini's G-07).
- **A save without the new per-player names plays to the bit as before** (rule 20's "off = identical"), and 3.0d's end converted
  is the control.
- **Deleted** (rule 7): 3.0e's games without lightning and plasma, lightning's pay cut, the fixed opponents without lightning, the
  rocket inputs for an owned launcher, the rail target's lift, the dead weapon-change and fire-button charges.

## Before the start

- **The start check, on the start save before any training step:** 200 games against 3.0d's end, level. With the floor, the lift
  and the rocket inputs as 3.0d's, the click trigger an exact copy, the old weapon scores at their full share and every new weight
  at zero, it plays as 3.0d's end apart from exactly these four: **the thin-line senses, the weapon-key mask, the absent-target
  mask, and the click trigger's forced-off frames.** (The randomness bonus and every counterfactual are learning terms and change
  nothing before the first update.) This replaces the ablation that was stopped before 3.0e.
- Rule 20's three tests. Each is run only on the owner's word.

## The run

**100 updates or 12 hours, whichever comes first** (owner: "100 updates 12 hrs"). A 200-game check every 20 updates against
3.0d's end (rule 21).

## What it should show

**The pass marks, in the owner's words:** "weapon usage more varied, specifically across the main three. more appropriate usage.
lg at unhittable range DOWN, rail usage UP." He set directions, not levels. The table's numbers are how each is read:
- **More varied across the main three:** weapon in hand and frags across lightning, rockets and rail more even than 3.0d's end.
- **More appropriate:** weapon in hand by distance, and by the weapon the enemy holds, no longer flat.
- **Lightning at unhittable range down:** lightning in hand beyond its reach while owning rail or rockets, down.
- **Rail usage up:** rail shots a minute while owning the rail, the rail's time in hand and its frags, up.

| Number, in the checks' real game against 3.0d's end | 3.0e's end | 3.0d's end |
|---|---|---|
| Time he owns a loaded rail; rockets; lightning; all three (per map too) | 7.2%; 40.2%; 71.1% | rail 11.3% |
| Rail shots a minute while owning it | 0.65 | 0.19 |
| Lightning in hand beyond its reach while owning rail or rockets | 52% | 71% |
| Weapon in hand by distance (close, middle, far): no longer flat | flat | |
| Weapon in hand by the weapon the enemy holds: differs | not read | |
| Rail fired with the crosshair off the point | 51% | 48% |
| Rocket and rail share of frags, and that it holds to the end | 9.5%; 0.4% | 7.2%; 0.0% |
| His lightning hit rate | 40.5% | 42.8% |
| Record | 58-142 | |
| **Read in the first 20 updates:** real damage dealt in the 1.5 s after a switch, against what the weapon counterfactual predicted, by weapon | not read | not read |
| **Read in the first 20 updates:** damage dealt minus damage taken in the 1.5 s after a switch, by weapon | not read | not read |

The two last rows test the assumption most likely to sink the run: that he draws the rail on the counterfactual's word and is shot
in the open during the reload (Gemini's first review, F-20).

**Five more readouts from update 1** (Gemini's G-11, decided W-163), so that if the run loses, the parts can be told apart:
1. **Each signal's push on turn and pitch:** the size of the gradient of the aim counterfactual, freelook, the usual pay and the
   size cost on the turn and pitch scores (2i's readout, the aim's part of it).
2. **His speed with the enemy out of view** (`legs.speed`, 311 units a second at 3.0d's update 100): alarm under 295. Tests
   freelook against strafe jumping.
3. **The rocket's and the plasma's hit rates, and the rail's aim error on the frame before it is ready:** tests what the aim
   counterfactual does to the weapons and frames it judges least.
4. **"The enemy" as his target in contact** (`d30.en_share_contact`, 15.0% at 3.0d's update 100): alarm under 10%. Tests the
   weapon price against over-collecting.
5. **The every-frame part's error by weapon and its rank order against the truth; shots on a crossing for the rail, rockets and
   shotgun beside "fired off the point":** tests the estimates the chooser and the prices read, and whether the click trigger
   stops firing on crossings (a falling off-the-point share is good only if the crossing shots do not fall with it).

**And for the dodge, from update 1:** the movement part's add on threat frames (the body keys' part and the whole), beside the
dodge signal's push (2e).

## Hand-set or assumed, and what would show each wrong

The values marked "Gemini" are its second review's (`docs/runs/3.0f/GEMINI_REVIEW_2.md`, question 14), taken as the starting set
(owner 12-12, W-164: "ok and ok"). "None proposed" means nobody has set it: `BUILD.md` asks for it.

| Hand-set or assumed | Value | Shown wrong by |
|---|---|---|
| He would aim another weapon as well as the one in his hand (2a, his error carried over) | | Real damage after a switch far below the counterfactual's prediction, by weapon |
| The weapon counterfactual fires when his seen crosshair crosses (2a) | | Real damage after a switch against the prediction, by distance: the rail's beyond 768 units below the others |
| The floor point's crossing (2a) | Within 30 units on the ground (Gemini) | Real rocket damage after a switch far below the prediction while the body lead's is close |
| The counterfactual's window (2a) | 1.5 s (Gemini: keep) | He never holds a weapon for a shot that is coming later (a rail kept out at range) |
| A faster kill scores better (2a) | `30 x (1 - seconds to the kill / 1.5)` points on a lethal kill (Gemini) | The share of finishes by rail or rocket against an enemy with 80 or less does not rise over 3.0d's by update 20 |
| His own splash (2a, 2b, 2c, 2e) | 0.9 (Gemini: keep) | Rockets fired under 120 units rise, or close-range self-splash a minute rises over half above 3.0d's; or rockets vanish up close where they win |
| Rockets judged at the better of the body lead point and the floor point (2a, 2c) | | Real rocket damage after a switch far below the prediction |
| The shell flies as the game's own (2a) | | Its hits do not match real rockets fired from the same aim |
| The machine guns' spread and the reload's spread worked out without a draw (2a, 2b) | | The machine guns' predicted damage far from their real damage at the same aim |
| The chooser's damage scale (3a) | 25 points (Gemini) | Lightning beyond its reach while owning rail or rockets stays over 60% at update 20 (too weak); the weapon odds' spread under 0.05 by update 5 (too strong) |
| The usual pay on the weapon choice (3a) | 0.2 where a shot could land, 1.0 otherwise (Gemini: keep) | His weapon in hand by the enemy's weapon is the same at a fixed distance by update 20 (0.2 drowned); lightning's far share stays over 60% |
| The old weapon scores faded (3a) | From 1 to 0 over updates 0 to 25, a straight line (Gemini) | The share of frames he keeps his weapon stays near 3.0e's start (98.9%) though the counterfactual differs |
| The randomness bonus on the weapon output (3g) | 0.02 (Gemini: keep) | An owned weapon not in hand falls under 0.2% of his odds on quiet frames in updates 1 to 10; or he never draws a weapon before a fight |
| The click trigger starts as 3.0d's fire score, forced off on frames it cannot fire (3c) | | The start check is not level; the rail's off-the-point share does not fall; or shots on a crossing fall with it |
| The price per missed beam shot (2b) | 0.05 x the weapon's damage a hit, doubled under 15% ammo (Gemini) | Blind fire over 0.005 (3.0d: 0.001): too small; lightning shots a minute down more than 20%, or his lightning hit rate down: too large |
| The aim judged over three frames, turn and pitch together, "closer is better" (2c) | 3 frames; `-0.1 x min(error / 15 degrees, 1)` (Gemini) | Full-speed turns over 0.45 of view frames (3.0d: 0.364) or his lightning hit rate under 0.39 in updates 1 to 20 |
| The usual pay's share on the aim where the aim counterfactual leads; the counterfactual's weight (2c) | 0.15; one lightning hit weighs 0.5 (Gemini) | The same |
| The aim kept on through the last 0.25 s of a click weapon's reload (2c) | 10 frames (Gemini) | The rail's aim error on the frame before it is ready no smaller than 3.0d's |
| Freelook: window, weighting, bell, weight, the turn off when airborne and fast (2d) | 2 s; `exp(-t / 0.5 s)`; 25 degrees; 0.15; over 330 units a second (Gemini) | The angle between his crosshair and the enemy when the enemy appears no smaller than 3.0d's end by update 20; his speed out of view under 295 |
| The dodge: threat frames, four frames (2e) | The enemy in view or a shell within about 0.3 s; 100 ms | Damage taken a minute in contact does not fall; or the movement part's add on threat frames does not fall while the dodge's push is strong |
| The dodge's scale (2e) | None proposed | |
| The weapon price's weight on the rocket, rail and lightning targets (2f) | 0.25, in units of 5 points, only where the pad was reachable (Gemini) | The rail as his target under 1% of readings on Battleforged and Campgrounds at update 20 (too weak or blocked by the pull); "the enemy" in contact under 10% (too strong) |
| The stack he was short by teaches nothing (2g) | 0 (owner; Gemini) | |
| The price's fading average (3e) | A minute of play, faded every alive frame (Gemini: keep) | The input's spread within a minute over three times its mean (too short); not under 37% of itself a minute after fights stop (too long) |
| The rail target's floor (3e) | 0.05 while the rail's price is above zero; 0.01 otherwise and for every other target (owner; the value Gemini's) | The rail as his target stays at 0% on Battleforged, Campgrounds, Furious Heights and Toxicity at update 20 while its price is high |
| The item picker not held (3e) | `h2_choice_warm = 0` (Gemini; as 3.0d and 3.0e) | |
| The size costs and decays (3f) | Click toward its start 0.01; chooser decay 0.01; per-weapon decay 0.01 x the share of frames in hand; the aim's shared add `0.001 x` its centred sum of squares; keys 0.01 (Gemini) | The aim's add under 0.03 at update 20 (held too hard) or over 0.45 with full-speed turns over 0.45 (too loose); the layers grow all run |
| Each signal's cap against the usual pay (2i) | None proposed | |
| Each signal's alarm line (2i) | None proposed | |
| The situation block's side part and every new layer at zero | | The start check is not level |
| The enemy's weapon as last seen or heard, with its age | | His choice does not differ by the enemy's weapon at the same distance |
| The enemy's ammo and weapon changes out of view as rough beliefs | | The brain's ammo readout no better than a constant out of view |
| "Turned toward him" (4) | 15 degrees (Gemini) | The readout on in over 60% of the frames the enemy sees him (too wide), or under 5% with its ranking (area under the curve) under 0.65 (too narrow) |

## Weaknesses, unasked

- **This does not make the rail a good choice in the open.** Standing in the open during a 1.5 s reload against lightning
  loses, and his movement still walks him into the open: the movement part pulls him hard in contact. Rail from cover with an exit
  is position, which is the meld's. The owner expects this ("*some* of that diversity will only be rewarded properly through
  strategy"). The two numbers read in the first 20 updates watch it; the dodge helps only over a tenth of a second.
- **The counterfactual sees 1.5 s.** It cannot value keeping a weapon out for what is coming.
- **It assumes the enemy would have done the same** had he held another weapon. Over 1.5 s that is nearly true; it is not true
  of an enemy who retreats from a rail. The dodge's version of this assumption is near exact (the enemy's 100 ms delay), but not
  exact: what the enemy hears in those frames (a jump) is not delayed the same way.
- **It leaves out knockback, flinch and his movement by weapon** (section 2, "What the counterfactuals do not carry"); only the
  usual pay's share carries them.
- **Rockets lean on an aim he has practised less,** and their off-hand aim does not train.
- **The labels come after the fact:** the last 1.5 s of every rollout teaches the weapon choice nothing, and an item reading whose
  arrival lies past the rollout's end has no price label.
- **What he knows of the enemy's bag is rough:** ammo boxes and weapon changes make no sound, and a quarter of rounds start from a
  recorded moment with inventories he never saw taken.
- **The dodge reaches into the old movement part** (its gate and its own network), which leaves at the meld. What it teaches the
  gate is not carried; what it teaches his body keys is.
- **It is built on the old stack,** which leaves at the meld. The simulator's side (the counterfactuals, the tables) carries over;
  the side part, the chooser, the triggers and the wiring are rebuilt there.
- **Many things open together** (the owner's rule: changes proposed as a unit open together): six new signals, new inputs, new
  readouts. If it fails, the start check, each signal's push readout and the five readouts above are what separate the parts.
- **The cost in rollout time is not measured:** the dodge runs the movement code for every playable key combination on every
  threat frame; the aim judges 2,135 pairs on every clear-line frame. `BUILD.md` measures both before the start.
- **Gemini's post mortem of 3.0e recommends no 3.0f** and going to the meld (`docs/runs/3.0e/GEMINI_POSTMORTEM.md`). The owner
  disagrees: the weapon choice inside the aim and fire mechanism has to exist in the teacher first.

## Research check

- Scoring an action by what the other actions would have paid, from a simulator that can replay the moment, is the idea behind
  counterfactual baselines in multi-agent learning (COMA) and "all-action" policy gradients; AlphaStar scored its choice among
  candidates with one shared scorer, as the chooser does over weapons. None of them is copied; the form here is the owner's.
- Holding each new signal to its own clipped step with a cap against the main signal is the trust-region idea of PPO applied per
  term; the per-term readout is how auxiliary losses are kept from swamping the policy gradient in practice.
- `docs/research/DUEL_STRATEGY.md` 1.11: lightning at middle range, rockets up close and against runners, rail from range and
  as the comeback weapon; "71% [LG] usage is not healthy"; rail spots need a safe position and an exit.

## Left for later

- **A counterfactual counting for more in a fight it would have decided** (owner: "it's a good idea but let's keep it for later.
  this is basically a focal loss kind of idea").
- **The empty-pad inference** (3.1's game log) and **the enemy's competency with each weapon** (section 4).
- **Grenades in the aim counterfactual** (2c).
- **The stack he was short by as a learning signal** (2g), and **ammo boxes and the other weapons' pads as targets** (3.1's item
  rows).
- **The counterfactual for lifting the mouse** (Gemini's G-12, rank 4): the meld.
- **Fight or leave** (the stretch item).

## Open

1. `BUILD.md`'s numbered questions: where the card is not yet precise enough to build, and the values marked "none proposed".
2. ~~"What the monitoring session reads"~~: written with the build (stage S6, W-177), below.

## What the monitoring session reads

Written 12-13 with the build (stage S6, W-177), from this card's own lines; nothing here is a new aim. The monitoring session reads each
line against the run's numbers and says what it sees; it never judges the run (the skill monitor-run). In this section every span in
backticks is a readout path and nothing else is: a path into the run's update records (one an update, his seats in training), or,
starting "summary.", a path into a check (200 games against 3.0d's end; "{he,opponent}" reads his seat | 3.0d's end, so 3.0d's level is
beside his in every check). Fetched with `python tools/run/readout.py --run 3.0f --path <paths>` (and `--check-series`, `--checks`,
`--key`). "Before" is the start row of --path (3.0d's last training record; it holds no "d30f" path) and the start check against 3.0d's
end (on the owner's word). "No number: cannot be read" means no readout holds it: the session says so and does not guess.

**The pass marks, in the owner's words:** "weapon usage more varied, specifically across the main three. more appropriate usage. lg at
unhittable range DOWN, rail usage UP." He set directions, not levels.

**More varied across the main three.**
- Weapon in hand and frags across lightning, rockets and rail, more even than 3.0d's end: in the checks
  `summary.seats.{he,opponent}.weapons.in_hand.{rl,rg,lg}` and `summary.seats.{he,opponent}.weapons.frag_share.{rl,rg,lg}`; in training
  `d30f.weapons.in_hand.{rl,rg,lg}` and `d30f.weapons.frag_share.{rl,rg,lg}`. The card: more even than 3.0d's (the opponent column); the
  rocket and rail share of frags holds to the end (3.0e's end 9.5% and 0.4%, 3.0d's 7.2% and 0.0%).
- Owning the main three loaded: `summary.seats.{he,opponent}.weapons.owning_loaded.{rg,rl,lg,all_three}`; in training
  `d30f.weapons.owning_loaded.{rg,rl,lg,all_three}`. The card's table: 3.0e's end 7.2%, 40.2%, 71.1%; 3.0d's end rail 11.3%. The owner:
  "Good players own all three weapons *most* of the time"; no level.

**More appropriate.**
- Weapon in hand by distance, no longer flat: `summary.seats.{he,opponent}.weapons.in_hand_by_distance.{close,middle,far}.{rl,rg,lg}`
  (close under 300 units, middle to 768, far beyond; the frames with the enemy in view). 3.0e at update 80 held rockets 29%, 30%, 31%.
- Weapon in hand by the weapon the enemy holds (as his eyes give it), differing:
  `summary.seats.{he,opponent}.weapons.in_hand_by_enemy_weapon.{rl,rg,lg}.{rl,rg,lg}`. No level.

**Lightning at unhittable range down.**
- `summary.seats.{he,opponent}.weapons.lightning_far_owning_rail_or_rockets` and `d30f.weapons.lightning_far_owning_rail_or_rockets`.
  3.0e's end 52%, 3.0d's 71%. The hand-set table: still over 60% at update 20 shows the chooser's scale too weak or the usual pay's 0.2
  drowning it (an alarm in tools.toml).

**Rail usage up.**
- Rail shots a minute while owning it: `summary.seats.{he,opponent}.weapons.rail_shots_a_minute_owning_rail` and
  `d30f.weapons.rail_shots_a_minute_owning_rail` (3.0e's end 0.65, 3.0d's 0.19); the rail's time in hand and frags in the lines above.
- Rail fired with the crosshair off the point, and shots on a crossing: `summary.seats.{he,opponent}.weapons.trigger_off_the_point.{rg,rl}`,
  `summary.seats.{he,opponent}.weapons.shots_on_crossing.{rg,rl}`; in training `d30f.trigger_off_the_point.{rg,rl,sg}`,
  `d30f.shots_on_crossing.{rg,rl,sg}`. 3.0e's end 51%, 3.0d's 48% off the point; a falling off-the-point share is good only if the
  crossing shots do not fall with it (G-11 5).

**His lightning hit rate and the record.**
- `summary.seats.{he,opponent}.hit_rates.{lg,rl,rg}`, `d30f.weapons.hit_rate.{lg,rl,rg}`. 3.0e's end 40.5%, 3.0d's 42.8%; the
  hand-set table: under 0.39 in updates 1 to 20 shows the aim's three-frame judgement or its 0.15 share too strong (an alarm).
- `summary.win_rate` at every check (rule 21: 200 games every 20 updates against 3.0d's end). A check under 40% is flagged at once
  (rule 18; an alarm). 3.0e's end 58-142.

**Read in the first 20 updates (the assumption most likely to sink the run, F-20).**
- Real damage dealt in the 1.5 s after a switch against what the weapon counterfactual predicted, by weapon:
  `d30f.after_switch.dealt.{rl,rg,lg}` beside `d30f.after_switch.predicted.{rl,rg,lg}`; and dealt minus taken:
  `d30f.after_switch.dealt_minus_taken.{rl,rg,lg}`. No level: shown wrong if the real damage after a switch is far below the prediction
  (by weapon; the rail's beyond 768 units below the others: no number by distance: cannot be read).

**The bounding rule (2i) and the five readouts of G-11.**
- Each signal's push beside the usual pay's (W-178: levelled with it automatically): `d30f.push.{weapon,fire,aim,freelook,price,dodge}.{signal,levelled,usual,ratio,scale,capped_share}`;
  their gradient on his memory against the usual pay's `d30f.memory.ratio.{gru,enc,attn}` (W-177: alarm over 3); any alarm
  `d30f.alarm_count` (its names at `d30f.alarms`). ANSWERS 4: scaled down by the cap in more than half the minibatches, or a push under a
  hundredth of the usual pay's (an alarm).
- 1. The pushes on turn and pitch: `d30f.aim_grad.{c2c,freelook,ppo,size}`. No level.
- 2. His speed with the enemy out of view: `d30f.speed_out_of_view` (3.0d's 311 at update 100): alarm under 295.
- 3. The rocket's and plasma's hit rates `d30f.hit_rate.{rl,pg}`, the rail's aim error on the frame before it is ready
  `d30f.aim_err_before_ready.rg`. Shown wrong: no smaller than 3.0d's (3.0d's in training: no number: cannot be read before the run).
- 4. "The enemy" as his target in contact: `d30f.en_share_contact` (3.0d's 15.0% at update 100): alarm under 10%.
- 5. The every-frame part against the truth: `d30f.every_frame.{rank_corr,hit_bce}`; shots on a crossing and off the point above.
- The dodge: the movement part's add on threat frames, the body keys' part and the whole, beside off them:
  `d30f.legs_add_threat.{body,all,off_body,off_all}` beside `d30f.push.dodge.signal`. Shown wrong if it does not fall while the dodge
  signal is strong (no level).

**The rest of the hand-set table.**
- The old weapon scores' fade: `d30f.wfade` (1 at the start, 0 from update 25). Shown wrong if the share of frames he keeps his weapon stays
  near 3.0e's start (98.9%): `d30f.weapons.weapon_key_no_switch`.
- The randomness bonus at 0.02: an owned weapon not in hand under 0.2% of his odds on quiet frames in updates 1 to 10: no number: cannot be
  read (the readouts hold no odds by quiet frame).
- The price and the rail's floor: `d30f.price.{rl,rg,lg,rail_floor_share}`; the rail as his target `d30f.weapons.target_rail_of_readings`
  (by map: no number in training records but 3.0e's `d30f.weapons.rail_by_map`); shown wrong if under 1% on Battleforged and Campgrounds
  at update 20 (too weak or blocked by the pull).
- The labels finished: `d30f.labels.{weapon,fire,aim_rows,freelook_rows,price}`; the fight ledger `d30f.ledger.{fights,margin,wrong_weapon,shots,lacked}`.
- The brain's new readouts' lessons: `d30f.brain.ahead30f`, `d30f.brain.tracker30f` (the tracker's lesson has no rows on a process's
  first update: its labels look 10 s ahead, past one rollout).
- The learner reads what played: `d30.played_vs_learner_logp.{mean_err,max_err}` (an alarm over 1e-3).
- Time each part takes: `d30f.secs.{tables,seat,labels,signals}`.

## Record

- 2026-12-12, W-142: he does not own the weapons (owner rejects "owning the rail 15.3% means he goes for it").
- W-143: the aim drill rejected.
- W-145: the idea: what every owned weapon would have dealt teaches the weapon choice.
- W-146, W-147: the outline; fire or hold added; fight or leave as a stretch; Gemini's post mortem of 3.0e read.
- W-148, W-149: the network read; click and hold triggers, the size cost, the floor and lift back to 3.0d, the rocket inputs in
  hand; each weapon at its own aim point, "he chooses; the answer teaches", weapon before body keys.
- W-150: the switch charge and the randomness bonus to go, the rows into his memory, the price's window.
- W-151 to W-156: the enemy's state into the weapon choice; his weapons and ammo kept by the brain, as rows of the same weapon
  knowledge; reloading and changing weapon; the sweep of the brain's readouts and three more.
- W-157, W-158: more beliefs, the item choice taught by the counterfactual, the aim scored for every step, the shared situation
  block, the fight's margin; the 0.02 switch charge found to be zero all along.
- W-159: freelook proposed; rockets, plasma and grenades out of the aim counterfactual (reversed for rockets and plasma, W-163).
- W-160: the tables "meld like"; the randomness bonus at 0.02; the weapon choice's usual pay at 0.2 or 1.0 on its own term;
  rockets at the better of two points; the enemy's bag kept as far as it can be known; weapon first in the meld; the two switch
  numbers; freelook approved; the first review's corrections.
- W-161: the pass marks in his words, the run's length and checks, the hand-set weights put to the reviewer.
- W-163: Gemini's second review: the aim over three frames, rockets and plasma in it; the dodge in; item prices on the rocket, rail
  and lightning targets only; the stack he was short by an input and a ledger line; the freelook fixes; two new brain readouts;
  the aim's size cost ten times, not 96; the rail's floor loosened; the old weapon scores faded; five readouts.
- W-164: the go to build; the dodge meets the old movement part through its gate, no easing by hand; one bounding rule for every
  new signal; Gemini's values as the starting set; the fight ledger by Gemini's definition. The card rewritten as one.
