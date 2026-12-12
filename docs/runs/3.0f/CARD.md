# 3.0f: the card

**Status: the design, decided by the owner, written as one card for Gemini's second review. Not built, no go asked.** Decided
2026-12-12 (`WORKLOG.csv` W-142 to W-161). What is still open is listed near the end.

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
| 15. The pull's floor at 0.1 | Back to 3.0d's 0.01. It came with his target "the enemy" falling from 11.8% to 6.5% at update 0 |
| 17. The rail pad's target lifted in the start save | Not made. The rail pad stayed at 3% of his target readings |
| 6 and 7 as built: the 30 rocket and lead inputs live whenever he owns a launcher | Back to "launcher in hand", see section 1 |

Their code is deleted, not left at a neutral value (rule 7).

## Kept from 3.0e, unchanged

- 4: a weapon key he cannot use is masked. 19: a target that leads nowhere for the whole round is masked, with the fix to the
  item picker's own learning term.
- 5 and 16: no decay on the weapon-key rows and the target rows.
- 8: his own splash priced at 0.9.
- 9 and 10: the thin-line shots and senses.
- 11 to 14: the eleven new inputs (reach, believed stack, seconds until each weapon could fire, "a hit would kill", the view's
  final turn, "nearest lightning gun: exists").
- 18: the weapon rows (`game/weapon_rows.py`); the aim and the trigger read the row of the weapon in his hand through their
  hidden layers and a final layer per weapon; the predicted aim point for every instant weapon; the trigger told where the
  crosshair will be after this frame's turn.

## The design

**In plain words.** The simulator makes the truth. On every frame it works out not only what he did, but what each other choice
would have done from the same place: every weapon, firing or holding, every step of his aim. Those answers teach the choices
that pay by trial cannot (the weapon, the trigger, the aim, the item he goes for). His network still makes every choice, from
what his senses give him; the truth is used only to judge. The facts each choice turns on are given to the part that makes it
directly, as tables built the way the meld's network will read them.

**What this is not.** No pay for holding or choosing a weapon, no weapon taken away, no drill, nothing dealt to him, no lesson
on his hands, no target lifted. The counterfactual answers are learning signals for one choice each; none is added to his pay.

### 1. The tables and the situation block

**Built "meld like"** (owner: "any of these ideas that can be made 'meld like' are the right designs to make"). The simulator
hands out his nine weapon rows, the enemy's nine weapon rows, the enemy block and the brain's beliefs (together: **the
situation block**) as structured tables in the form the meld's network will read: `docs/design/TABLES.md` sections 4 and 5,
each cell a value and a "known" flag beside it. They are stored once beside the frame, not flattened into some 500 new columns
of the old input list (flattened, they would be stored twice, and widening the first layer by zero columns changes how its sums
are rounded, so the start save would not draw what 3.0d's end draws).

**How the teacher reads them.** A small side part reads the tables, one shared layer over the rows of a kind. Its output starts
at exactly zero. It is added to the memory's input, and each part of the aim and fire mechanism (the weapon chooser, the body
keys, the aim, both triggers) reads it through a layer of its own that starts at zero; so does the item picker for the facts that
bear on its choice. No part depends on his memory to pass a fact along (owner: "we need the GRU memory, but asking it to do
*everything* in terms of forcing him to use the right things is optimistic. So, let's audit for other places where we can nudge
the GRU memory with the 'right' output being also directly fed in"). At the start every new weight is zero and the start save
plays as 3.0d's end apart from the differences named under "Before the start". What is built in `game/` carries into 3.1
unchanged; the side part in `teacher/` leaves with the teacher.

**His nine weapon rows** (`game/weapon_rows.py`, kept from 3.0e, item 18). He should always know what each weapon could do
(owner on hiding them: "in general this *shouldn't* be the case"). Changed: the aim point, the expected damage of a hit, "a hit
would kill" and the own-splash risk are worked out for a weapon he does **not** own too; ownership is one column ("owned"). Today
they are made only for owned weapons (`game/weapon_rows.py:260` the rocket and plasma lead, `:274` the grenade arc, `:302-303` the
shotgun's damage, `:318` and `:329` the own splash). The rocket's floor point is made off-hand by a helper of its own (today it is
made only inside the rocket inputs' group, `game/game_inputs_belief.py:41`, which runs only for the seats `rocket_ready` allows,
`:9-15`, and keeps the floor point at `:98` and `:185`).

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
  exactly (`game/inputs_groups.py:175`, `_in_enemy_shots`: the seconds of that weapon's reload left after the shot he saw or
  heard), not learnt;
- **the enemy is changing weapon**, a seen fact: the switch seen in view, with the switch time left.

**The enemy's weapon record is kept only from what he could know:** what he saw in view, a shot he saw or heard, the hum of a
rail or lightning gun within 500 units (`HUM_RANGE`, `game/game_base2_pay.py:230`); with its age; cleared at the enemy's
death as he knows it. Never the game's every-frame record: `_sm_note` (`game/game_senses_sight.py:182-203`) keeps the enemy's
weapon every frame whether he is in view or not (line 190), and today's inputs are fair only because they multiply it by "in
view" (`game/inputs_groups.py:111`).

**The enemy block** (owner: "The enemy's state needs to feed into weapon choice ... enemy weapon in hands <--- crucial ... The
idea being that your weapon choice is sort of a rock paper scissors game with the opponent. I think this is a missing piece").
One block, the same beside every weapon's row, every fact as his own senses give it (seen with his sight delay, or believed):
- the enemy's health, his armor and his total stack (owner: "armor and health apart AND total stack why not");
- his believed distance, and his speed: toward or away, and across the view;
- seen now, and how long since he was **seen** (today's clock is reset by hearing too, `game/game_senses.py:131`; this one counts
  sight only);
- the enemy firing, as seen or heard; the height between them and which is higher; **the enemy in the air** (as the existing
  input has it, `game/inputs_groups.py:119`).

**His own facts in the block:** his health, armor and stack; **cover within a step**: the four cover flags that exist ("cover:
in cover", "cover: step left", "step right", "step back", made in `game/inputs_groups_world.py`, inputs 46 to 49 in `SPEC.md`).

**The brain's beliefs in the block** (section 4): he is coming for me, going for the mega, going for the red armor; he is
shooting at me; he has me in view while I cannot see him; who dies first within 5 s of a contact, the damage each way, and the
margin; the race for the mega and the red armor; the enemy out of ammo, or nearly, for the weapon in his hand; where the enemy
will be when a switch completes (his believed distance in half a second against each weapon's reach).

**The every-frame part's answers in the block** (section 3): what each of his weapons would deal from here, and "a shot now would
hit", per weapon.

**Who reads what most** (the audit, owner: "yes to all"). Every part reads the whole block; these are the facts each was audited
for:
- **the aim:** the bearing to where the enemy is believed to be, and to where he will next appear (aiming before he shows);
- **the body keys:** the nearest enemy shell, the seconds until it passes and on which side (dodging); inside or outside the
  enemy's reach, and the enemy reloading (back off, or push while he cannot fire);
- **the triggers:** his ammo left for this weapon;
- **the item choice:** who reaches the mega and the red armor first (the brain's race readout, which nothing reads today); for
  the target "the enemy", who dies first and by how much.

### 2. The counterfactuals

Each is worked out by the simulator from its truth, for every seat, and is a learning signal for one choice only.

**2a. What every weapon would have dealt** (the weapon's counterfactual). For every frame and each of the nine weapons: the
damage it would have dealt the enemy over the next 1.5 s (the rail's reload) had it been in his hand.
- **At its own aim point** (owner: "It should be weapon conditional"). His crosshair is placed for the weapon in his hand; a
  rocket aims ahead of the enemy and at the floor where lightning aims at the body. So each weapon is scored at its own aim point
  (its row's), with his present aiming error carried over to it. **Rockets are judged at the better of two:** the body lead point
  and the floor point (the row's lead point today is the body's, `game/weapon_rows.py:269`; a miss of a few degrees at the body
  flies on, at the floor it still splashes).
- **Fired as he could have fired it:** when that weapon is ready and **his seen crosshair** crosses its aim point (what he
  perceives, with his sight delay and error), then waiting out its reload. Each such shot is then traced against the truth. Not on
  the best frame of the window, and not when the true box is crossed: when his seen crosshair was on the point, a shot hit the true
  box on 77.9% of frames, 62.7% at 768 to 1,200 units and 47.9% beyond (W-130).
- **Ready as the game makes it ready:** the weapon in his hand when its reload is over; a weapon not in his hand after the real
  lock, the last shot's reload plus the switch's 0.425 s (`game/game_hand.py:468`).
- **Instant weapons** (rail, lightning, machine guns, shotgun, gauntlet) by the game's own trace. **Projectiles** (rockets,
  plasma, grenades) by a shell that deals nothing, flown by the game's own flight code. A shell launched inside the window is
  flown to its end, so a second rocket is not cut off by the window's edge.
- **It stops at the enemy's death:** the damage is capped at his stack, and a faster kill scores better than a slower one of the
  same damage (an 80-point rail that kills now beats lightning's 180 over 1.5 s against an enemy with 70).
- **His own splash is subtracted at 0.9** (the price kept from 3.0e, item 8).
- **A label after the fact:** a frame's answer is finished 1.5 s later (and when its shells land), so it is stored when it is
  finished; the last 1.5 s of a rollout (60 of its 384 frames, `settings/train30.toml:166`) carries none. The existing rail counter
  (`game/game_pay_combat.py` `_rw_frame`) is where the code starts; its trigger on the true box (`:212-218`) is not kept.

**2b. Fire or hold** (the trigger's counterfactual), for the weapon in his hand:
- **A click weapon** (rail, rockets, shotgun, grenades), judged on a frame it can fire: "fire now" against "the first crossing if
  he waits", within the weapon's reload; own splash subtracted at 0.9 on both sides. So holding past a graze for a center hit
  a moment later scores, and a missed shot that cost the reload scores below holding.
- **A beam** (lightning, machine guns, plasma), judged over the fire finger's hold (4 frames, `FIRE_HOLD`,
  `settings/game.toml:111`): the damage of firing for those frames against not firing, with a small price per missed shot so a
  miss is not free (the ticks fall every 2 to 4 frames, `W_REFIRE`, `game/game_base1_const.py:91`, so one frame alone often
  scores nothing either way).

**2c. The aim with a clear line** (owner: "we're basically doing a mini gradient descent problem on the aim and fire network? I
like this"; "Let's do it. This is a fantastic idea"). On a frame with a clear line to the enemy, with an instant weapon in hand:
each of the 61 turn steps and 35 pitch steps is run through his real hand (`game/game_hand.py` `hand_turn`, its inertia and
limits) and the simulator says whether the shot would have hit. His turn and pitch odds are moved toward the steps that hit. He
still sees the enemy late and aims with a human hand; only the judging uses the truth, as all his pay does.
- **A click weapon is judged only on a frame it can fire;** between shots the usual pay steers the view.
- **Each step is judged with the same hand noise he actually drew that frame,** so the answer is about his choice, not his luck.
- **Rockets, plasma and grenades are left out for now** (owner: "ok"): judging one step means flying a shell, 96 shells a frame.
  They keep the weapon's and the trigger's counterfactuals.
- On these frames the counterfactual leads and the usual pay keeps a small share.
- **Full-speed turns and view jitter are alarm lines only,** no new penalty (owner: "these are just alarms right? I would expect
  the gradient descent on the aim should somewhat correct this").

**2d. The view with no enemy in view** ("freelook"; owner: "looking where you are running is not so much needed. the only thing
that really dictates where you look is strafe jumping which has a certain pull on the mouse movement that is necessary. We need
'freelook' when moving to keep him focused on areas that matter most - where the enemy is likely to emerge from, etc."; the
design: "good, I approve"). On frames without the enemy in view, his turn and pitch steps are judged by the simulator's truth
of where the enemy next comes into view: how close each step leaves his crosshair to that point when the enemy appears. It is
used on frames where the enemy appears within the window ahead (hand-set, 2 s). The usual pay keeps its share, so the mouse's pull
in strafe jumping is still learnt. Like 2a it is a label finished after the fact.

**On every other frame** (the enemy in view with a rocket, plasma or grenade in hand; a click weapon between shots) the usual pay
alone steers the view.

**2e. The missing weapon, and its ammo** (owner: "Good players own all three weapons *most* of the time"; "By 'penalizing' him
for not having or using the rail at distance, he *should* learn how to use it right?"; "let's press this further and fully
utilize the counterfactual idea"). On every frame with the enemy in view, for each weapon he does not own: how much more it would
have dealt than his best owned one, or zero. That is **the price of a missing weapon.** It is used twice:
- as an input to his item choice (section 3e), read from the every-frame part's estimates, never the simulator's truth;
- as a learning signal for his item choice only: at each of his target decisions a weapon's pad is credited by its price, from the
  simulator's own counterfactual. **Ammo by the same sum:** a weapon with no ammo is a weapon he lacks, so its ammo box carries the
  price. At a modest weight at first: the counterfactual flatters a weapon he has not practised.

**2f. The stack he was short by** (owner: "I think this is a great idea ... This kind of learning is exactly what I keep sort of
forgetting we can do. let's try to exploit it more"). At a fight's end the simulator knows the margin: the stack the winner had
left. "With 40 more armor I would have won that" is arithmetic on what happened. A fading average of the stack he was short by in
fights he lost is the price of armor and health: an input to his item choice and a learning signal for those targets, as the price
of a missing weapon is (2e). At a modest weight.

**2g. The fight ledger,** a readout, not a signal: for each fight he lost or failed to finish, the margin beside what the
counterfactuals count for that same fight: damage lost to the wrong weapon, to shots not taken or wasted, to the aim, to a weapon
he did not own. It says what cost him the fight. Sums only.

**What the counterfactuals do not carry.** 2a counts the damage he deals, which depends on where the enemy is and how he moves, so
the enemy's state shapes it; of the damage he takes it counts his own splash and the fire a quick kill stops. It does not count
the knockback and flinch his hits put on the enemy, nor his movement changing with the weapon (section 3b); those reach the choice
through the usual pay's share and the situation block. The part of "rock paper scissors" that is about what the enemy's weapon
does to him over the next seconds comes the same way.

### 3. The network parts

**3a. The weapon chooser, inside the aim and fire part.** One small network, the same for every weapon, reads his memory, that
weapon's row and the situation block, and gives one score per weapon. It starts at zero, so the start save chooses as 3.0d's end.
- Because the same network scores every weapon, what it learns about reach against distance for lightning holds for the rail.
- **"Press nothing" and the held weapon's key are one action** (the game plays both as "keep the weapon", `game/game_keys.py:84`
  and `:155-158`, and the old layer gives "press nothing" a score of +3.3, W-158). So the chooser's score for the held weapon goes
  onto both; its score for each other owned weapon onto that weapon's key. The old layer's weapon scores are frozen or faded out
  (which of the two is open, below) so they do not fight the chooser. The item picker's own weapon scores stay frozen at zero and
  unused.
- **He chooses; the answer teaches** (owner: "A"). The chooser's scores are his odds; the weapon counterfactual (2a) moves them.
  It learns by the all-action form: on frames the weapon finger is free (a weapon key can be pressed: 4 frames after the last
  press, `game/game_keys.py:86`), every owned weapon is weighted by its chance of being played (for the held weapon, "press
  nothing" plus its key), and the chooser raises the expected damage of the choice: the sum over his weapons of that chance times
  what the weapon would have dealt. It is the weapon choice's learning signal and nothing else's.
- **The usual pay still acts on the weapon choice:** a fifth of it (0.2) on frames where a shot could land (some weapon's
  counterfactual above zero), all of it (1.0) otherwise, so out of combat he still learns to draw a weapon before a fight.
- **The weapon output learns through its own clipped term,** taken out of the joint ratio of the 13 outputs
  (`teacher/train/ppo_epoch30.py:75` sums every output's log-chance into the one ratio of `:106`), so a weapon choice that moves
  fast does not clip the aim's and the movement's learning.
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
- **Click** (rail, rockets, shotgun, grenades): a trigger of its own, with its own score. It starts as 3.0d's fire score exactly
  (its weights copied from it), so it answers as 3.0d's does.
- **The click trigger is asked only on a frame the weapon can fire, by the game's own test** (the frame the shot would leave:
  `game/game_weapons.py:324` lowers the reload before `:328` tests it, so a test read from the row's "seconds until it could fire"
  would miss the first ready frame). On a click weapon's frames that cannot fire, the fire key is forced off, so the fire finger's
  4-frame hold (`game/game_keys.py:115`) never locks the ready frame. This changes play at update 0 and is named in the start check.
- Each learns from the fire-or-hold counterfactual (2b) in its own terms. In 3.0e's end check he fired the rail with the crosshair
  off the point on 51% of shots, because its trigger was a small add on a "fire" score learnt on lightning.

**3d. The every-frame part.** "What each of his own weapons would deal from here" and "a shot now would hit", per weapon, are
worked out by a small part that runs every frame (40 a second) on his brain's belief, his weapon rows and the enemy block, cut
from the brain's own learning (its gradient does not reach the brain). It is trained on the simulator's counterfactual (2a). It is
not a readout of the brain, which ticks 5 times a second (`teacher/belief.py`: a tick every 8 frames) and does not read the weapon
rows; his crosshair moves too much in 0.2 s. The chooser and the price of a missing weapon read this part, never the truth.

**3e. The item choice's prices.** The price of each missing weapon (2e) and the price of armor and health (2f) are inputs to the
item picker, each through a weight that starts at zero.
- **The price is a fading average, the last minute counting most:** it is added to on frames with the enemy in view and faded on
  every alive frame, so "a minute" is a minute of play (faded only in view, the enemy being in view on 17.6% of frames in 3.0d,
  it would be some four minutes). Carried through his deaths, reset at a game's start.
- **The input is zero for a weapon he owns, and for a weapon the map does not have.**
- Nothing pays him for a pickup and no target is lifted.
- Two settings stand in its way and are kept, named in the hand-set table: the item picker is held for its first 10 updates
  (`h2_choice_warm = 10`, `settings/train30.toml:51`), and the pull's floor at 0.01 (`:93`) weighs against a pad he never
  chose.

**3f. Regularization** (owner: "Add the need for regularization because it seems that that was also a problem"). In 3.0e the
per-weapon layers paid no size cost and grew all run.
- **The click trigger:** a size cost pulls it toward where it **started** (3.0d's fire score), not toward zero; toward zero it
  would fire at random.
- **The chooser:** no size cost on its scores; plain weight decay on its weights.
- **The aim:** its size cost made as strong per step as fire's (today the cost is divided by the number of an output's values,
  `teacher/train/move_aim.py:204`, 96 for the aim against 1 for fire).
- **The per-weapon layers** (aim and trigger): weight decay in proportion to the frames their weapon is in his hand, so the
  rail's layer is not shrunk while the rail is in the bag, and every weapon pays the same per frame held.
- **The body keys' weight on the row:** the part's size cost, as today.

**3g. The randomness bonus on the weapon output: cut from 0.5 to 0.02** (owner: "The counterfactual is a better way of handling
the bonus idea"; the floor: W-160). The bonus (`ent_heads`, `settings/train30.toml:143`, the weapon's 0.5) paid him to stay
undecided between weapons so he would try them. With every weapon scored on every frame he need not try one to learn about it in
a fight. It is not cut to zero: out of combat the counterfactual says nothing, and he must still try drawing a weapon before a
fight. **No charge for a weapon change exists:** the 0.02 charge in the code is multiplied by a weight that is 0
(`game/game_pay.py:42`, `COST_FIRE_W = 0.0` in `settings/game.toml:204`); those dead terms are deleted (rule 7). The only cost of
a change is the game's 0.425 s. Changing weapon often is not a fault (owner: "there's no problem at all with changing weapons 28
times a minute").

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
  simulator's fight labels, 5 s late), I die and he dies within 5 and 10 s, contact within 2 and 5 s, "in control". Nothing of the
  policy reads these today.
- `teacher/ahead.py`: his place in 1, 2 and 4 s, **what he is going for** (over all his targets: from it "he is coming for me, he
  is going for the mega, he is going for the red armor"), when he next appears, the race for the mega and the red armor.
- `teacher/track_z.py` and `control.py`: the zone he is in, his speed and direction; "in control".

**New readouts** (owner: "the brain absolutely should be keeping track of enemy weapons in possession and their ammo"; "he is
chasing me, he is shooting at me ... he is going for mega/red armor"; "yes, add those three"):
- **The enemy's weapons, all nine, and his ammo for each:** the six-weapon readout widened, from what he has seen and heard (the
  enemy holding, firing or taking a weapon; shots counted; the enemy's deaths). **Kept only as far as it can be known:** ammo
  boxes make no sound (`game/game_step.py:242-243`: a pickup is heard only for the mega, the armors and weapons) and a weapon
  change makes none (`game/game_hand.py:464-468`), so out of view both are rough beliefs. Accepted (W-160).
- **He is shooting at me:** his shots seen or heard, with "turned toward me" and the damage being taken.
- **The enemy has him in view, and is turned toward him,** while he cannot see the enemy. With the enemy's reach it says whether he
  is under fire he cannot answer.
- **The damage each way within 5 s of a contact,** beside the existing "who dies first". It is the long-run side of the weapon
  choice that the 1.5 s counterfactual cannot see.
- **The margin, predicted at a fight's start:** the stack the winner will have left (2f). It is the fact "fight or leave" turns on.
- **The enemy out of ammo, or nearly, for the weapon in his hand** (from the ammo belief); **where the enemy will be when a switch
  completes** (from his predicted place in half a second).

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

## What the build must also do

- **The network loads beside 3.0d's control and league files.** Today the layouts are values of the Python module, one set per
  process (`teacher/torch_policy.py:140`), and a second save with other layouts is refused (`teacher/policy_check.py:62`); the save
  format knows the input lists "30d" and "30e" only (`teacher/train/save30.py:19`) and the movement-and-aim part versions 1 and 2
  (`teacher/train/move_aim.py:85`). The checks load 3.0f beside 3.0d's end, and the learner loads 3.0d saves as league opponents:
  layouts are kept per network, not per process.
- **One seat runner for the trainer, the checks and the server** (rule 9). The price's state (3e, carried through deaths, reset at
  a game's start) and the every-frame part (3d) run in one place that the trainer's rollout, the checks (`checks/torch_seats.py`,
  which traces the network's step, `:164`) and the server (`server/seat.py`, which runs the frame's phases and `observe()` itself,
  `:428-433`, and starts a game at `new_game`, `:257`) all call. The exact numbers fed to the network are stored in the rollout, so
  the learner's log-chances match the played ones (the check in `teacher/train/ppo_prep30.py`).

## Before the start

- **The start check, on the start save before any training step:** 200 games against 3.0d's end, level. With the floor, the lift
  and the rocket inputs as 3.0d's and every new weight at zero, it plays as 3.0d's end apart from exactly these four: **the
  thin-line senses, the weapon-key mask, the absent-target mask, and the click trigger's forced-off frames.** (The randomness bonus
  is a learning term and changes nothing before the first update.) This replaces the ablation that was stopped before 3.0e.
- Rule 20's three tests.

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
in the open during the reload (Gemini's review, F-20).

## Hand-set or assumed, and what would show each wrong

| Hand-set or assumed | Shown wrong by |
|---|---|
| He would aim another weapon as well as the one in his hand (2a, his error carried over) | Real damage after a switch far below the counterfactual's prediction, by weapon |
| The weapon counterfactual fires when his seen crosshair crosses (2a) | Real damage after a switch against the prediction, by distance: the rail's beyond 768 units below the others |
| A window of 1.5 s | He never holds a weapon for a shot that is coming later (a rail kept out at range): the usual pay's share too small or the window too short |
| The counterfactual capped at the enemy's stack, a faster kill better (the size of that edge hand-set) | He keeps lightning on an enemy one rail would kill: the share of kills by a single rail or rocket at the enemy's low stack does not rise |
| His own splash at 0.9, inside 2a and 2b | Rockets fired under 120 units rise, or rockets vanish up close where they win |
| Rockets judged at the better of the body lead point and the floor point | Real rocket damage after a switch far below the prediction |
| The shell flies as the game's own | Its hits do not match real rockets fired from the same aim |
| The usual pay on the weapon choice at 0.2 where a shot could land, 1.0 otherwise | At too little, the choice is short-sighted; too much and lightning's loop returns: lightning's share of time in hand does not move |
| The weapon output on its own clipped term | The aim's and movement's clipped share rises over 3.0d's |
| The old weapon scores frozen or faded | The share of frames he keeps his weapon stays near 3.0e's start (98.9%) though the counterfactual differs |
| The randomness bonus at 0.02 | His weapon odds collapse onto one weapon in the first updates; or he never draws a weapon before a fight |
| The click trigger starts as 3.0d's fire score, forced off on frames it cannot fire | The start check is not level; the rail's off-the-point share does not fall |
| A beam judged over the 4-frame hold, a price per missed shot (its size hand-set) | Lightning fired with no line rises (blind fire); or his lightning hit rate falls as he stops firing |
| The aim counterfactual leads on frames with a clear line; the usual pay's small share there | Full-speed turns or view jitter above 3.0d's end; or his lightning hit rate does not rise |
| The freelook window, 2 s | The angle between his crosshair and the enemy when the enemy comes into view is no smaller than 3.0d's end |
| The size cost toward the click trigger's start; weight decay on the chooser and, by frames in hand, on the per-weapon layers (weight 0.01); the aim's cost per step as fire's | The layers still grow all run, with more frames at full turn speed or more view jitter than 3.0d's end; or the layers do not learn |
| The price's fading average, a minute, faded every alive frame | His ownership does not move though the price is large; or it chases one bad fight |
| The item picker held for its first 10 updates (`h2_choice_warm`) | No change in his targets by update 20 |
| The pull's floor at 0.01 against a pad he never chose | The rail pad stays at 0% of his targets on the maps where it is today (Battleforged, Campgrounds, Furious Heights, Toxicity) while its price is high |
| The item choice's learning signals (2e, 2f) at a modest weight | He runs for a weapon or armor into a lost fight; or his targets do not move |
| The situation block's side part and every new layer at zero | The start check is not level |
| The enemy's weapon as last seen or heard, with its age | His choice does not differ by the enemy's weapon at the same distance: weapon in hand by the enemy's weapon |
| The enemy's ammo and weapon changes out of view as rough beliefs | The brain's ammo readout no better than a constant out of view |
| "Turned toward him" (how far turned counts; the cone hand-set) | The readout is on whenever the enemy has him anywhere in view |
| The movement part unchanged (it adds 39.5 to his scores in contact, `docs/design/MELD.md` section 7) | Damage dealt minus taken after a switch to the rail below zero while the check is under 40% |

## Weaknesses, unasked

- **This does not make the rail a good choice in the open.** Standing in the open during a 1.5 s reload against lightning
  loses, and his movement still walks him into the open: the movement part pulls him hard in contact. Rail from cover with an exit
  is position, which is the meld's. The owner expects this ("*some* of that diversity will only be rewarded properly through
  strategy"). The two numbers read in the first 20 updates watch it.
- **The counterfactual sees 1.5 s.** It cannot value keeping a weapon out for what is coming.
- **It assumes the enemy would have done the same** had he held another weapon. Over 1.5 s that is nearly true; it is not true
  of an enemy who retreats from a rail.
- **It leaves out knockback, flinch and his movement by weapon** (section 2, "What the counterfactuals do not carry"); only the
  usual pay's share carries them.
- **Rockets lean on an aim he has practised less,** and their off-hand aim does not train.
- **The labels come after the fact:** the last 1.5 s of every rollout teaches the weapon choice nothing.
- **What he knows of the enemy's bag is rough:** ammo boxes and weapon changes make no sound, and a quarter of rounds start from a
  recorded moment with inventories he never saw taken.
- **It is built on the old stack,** which leaves at the meld. The simulator's side (the counterfactuals, the tables) carries over;
  the side part, the chooser, the triggers and the wiring are rebuilt there.
- **Many things open together** (the owner's rule: changes proposed as a unit open together). If it fails, the start check and the
  readouts above are what separate the start from the idea.
- **Gemini's post mortem of 3.0e recommends no 3.0f** and going to the meld (`docs/runs/3.0e/GEMINI_POSTMORTEM.md`). The owner
  disagrees: the weapon choice inside the aim and fire mechanism has to exist in the teacher first.

## Research check

- Scoring an action by what the other actions would have paid, from a simulator that can replay the moment, is the idea behind
  counterfactual baselines in multi-agent learning (COMA) and "all-action" policy gradients; AlphaStar scored its choice among
  candidates with one shared scorer, as the chooser does over weapons. None of them is copied; the form here is the owner's.
- `docs/research/DUEL_STRATEGY.md` 1.11: lightning at middle range, rockets up close and against runners, rail from range and
  as the comeback weapon; "71% [LG] usage is not healthy"; rail spots need a safe position and an exit.

## Left for later

- **A counterfactual counting for more in a fight it would have decided** (owner: "it's a good idea but let's keep it for later.
  this is basically a focal loss kind of idea").
- **The empty-pad inference** (3.1's game log) and **the enemy's competency with each weapon** (section 4).
- **Rockets, plasma and grenades in the aim counterfactual** (2c).

## For the reviewer: the hand-set weights

Each number below was set by the design session without the owner's word on its value (owner: "Ok, let's review them at some
point, put it in the GEMINI review"). Where the design session proposed no number, the table says so.

| Weight | Proposed | What it trades |
|---|---|---|
| The price of a missing weapon, its weight as a learning signal for the item choice (2e) | No value proposed ("modest at first") | Too high: he runs for a weapon he has not practised (the counterfactual flatters it) and into lost fights; too low: his ownership does not move |
| The price of missing armor and health, its weight for the item choice (2f) | No value proposed ("modest") | Too high: he leaves fights to stack up; too low: "with 40 more armor I would have won" teaches nothing |
| The freelook window (2d) | 2 s | Longer: more frames judged, but a farther appearance depends on more than this step; shorter: fewer frames, each judged more fairly |
| The price per missed beam shot (2b) | No value proposed by the design session (Gemini's first review suggested 0.25 damage points a missed shot) | Too high: he stops firing on a hard target; too low: a miss is free and blind fire is taught |
| The weapon output's randomness floor (3g) | 0.02 (from 0.5) | Higher: he keeps trying weapons out of combat, but the counterfactual's lead is blunted; lower: the weapon odds may collapse onto one weapon |
| The usual pay's share on the weapon choice (3a) | 0.2 where a shot could land, 1.0 otherwise | More in combat: the long run is seen, but lightning's loop may return; less: the choice sees only 1.5 s |
| The usual pay's share on the aim on clear-line frames (2c) | No value proposed ("a small share") | More: the aim counterfactual's lead is blunted; less: what it cannot see (the next shot's setup, knockback) is lost |
| The size costs and decays (3f) | 0.01 (the part's existing weight) for the click trigger's pull to its start, the chooser's weight decay and the per-weapon decay by frames in hand; the aim's cost per step made as fire's | Stronger: the new layers cannot learn; weaker: they grow as in 3.0e (more full-speed turns, more jitter) |
| The counterfactual's window (2a) | 1.5 s (the rail's reload) | Longer: values keeping a weapon out for what is coming, but the enemy "doing the same" grows less true and the label comes later; shorter: slow weapons are cut short |
| The price's fading (3e) | A minute of play, faded every alive frame | Longer: steady, but slow to notice he now owns or needs the weapon; shorter: it chases one bad fight |

## Open

1. The hand-set weights: to be reviewed (the section "For the reviewer: the hand-set weights" above). Also not yet set: the edge of a faster kill (2a), the scale that turns damage
   into the chooser's learning (3a), the cone of "turned toward him" (section 4).
2. Whether the old layer's weapon scores are frozen at 3.0d's values or faded out (3a).
3. How a freelook step's score reaches the moment the enemy appears (2d): the step alone, or with his later turns as he made them.
4. "What the monitoring session reads": written with the build, when the readouts' names exist.
5. Gemini's second review.

## Record

- 2026-12-12, W-142: he does not own the weapons (owner rejects "owning the rail 15.3% means he goes for it").
- W-143: the aim drill rejected.
- W-145: the idea: what every owned weapon would have dealt teaches the weapon choice.
- W-146, W-147: the outline; fire or hold added; fight or leave as a stretch; Gemini's post mortem of 3.0e read.
- W-148, W-149: the network read; click and hold triggers, the size cost, the floor and lift back to 3.0d, the rocket inputs in
  hand; each weapon at its own aim point, "he chooses; the answer teaches", weapon before body keys.
- W-150: the switch charge and the randomness bonus to go, the rows into his memory, the price's window; the card written.
- W-151 to W-156: the enemy's state into the weapon choice; his weapons and ammo kept by the brain, as rows of the same weapon
  knowledge; reloading and changing weapon; the sweep of the brain's readouts and three more.
- W-157, W-158: section C (more beliefs, the item choice taught by the counterfactual, the aim scored for every step, the shared
  situation block, the fight's margin); corrected: the 0.02 switch charge had been zero all along.
- W-159: where he looks with no enemy in view (freelook proposed); rockets, plasma and grenades out of the aim counterfactual.
- W-160: the tables built "meld like" (in place of new inputs at zero weight in the flat list); the randomness bonus at 0.02 (in
  place of removed); the weapon choice's usual pay at 0.2 or 1.0 on its own clipped term; rockets at the better of two points; the
  enemy's bag kept as far as it can be known; weapon first in the meld too; the two switch numbers; freelook approved; the
  corrections from Gemini's review written into the design (among them: "damage taken is the same whichever weapon he holds"
  withdrawn; reloading and a seen weapon change wired, not learnt; the weapon estimates from an every-frame part, not the brain).
  The card rewritten as one.
- W-161: the pass marks in his words (directions, no levels), the run (100 updates or 12 hours, a check every 20 updates),
  the hand-set weights put to the reviewer.
