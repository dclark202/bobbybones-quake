# 3.0f: the card

**Status: the design, written for review. Not built, no go asked.** Decided with the owner on 2026-12-12 (W-142 to W-150).
What is still open is listed at the end.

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
| 6 and 7 as built: the 30 rocket and lead inputs live whenever he owns a launcher | Rewired, see B4 |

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

## New

### A. The simulator scores the choices he did not make

**In plain words.** The simulator makes the truth. On every frame it works out not only what he did, but what each other
choice would have done from the same place. That teaches the weapon choice and the trigger, which pay by trial cannot.

**A1. What every weapon would have dealt.** For every seat, every frame and each of the nine weapons: the damage it would have
dealt the enemy over the next 1.5 s (the rail's reload) had it been in his hand.
- **At its own aim point** (owner: "It should be weapon conditional"). His crosshair is placed for the weapon in his hand, and
  a rocket aims ahead of the enemy and at the floor where lightning aims at the body. So each weapon is scored at its own aim
  point (the one its weapon row already holds), with his present aiming error carried over to it.
- **Fired as he could have fired it:** when it is ready and the crosshair first crosses, then waiting out its reload; for a
  weapon not in his hand, only after the game's 0.425 s switch time. Not on the best frame of the window.
- **Instant weapons** (rail, lightning, machine guns, shotgun, gauntlet) by the game's own trace. **Projectiles** (rockets,
  plasma, grenades) by a shell that deals nothing, flown by the game's own flight code.
- Stored per frame beside the weapon rows. The existing rail counter (`game/game_pay_combat.py` `_rw_frame`) is where this starts.

**A2. What the other fire choice would have done,** for the weapon in his hand: a shot not taken that would have hit; a shot
taken that missed and cost the reload; for a beam, the damage of this frame's tick.

### B. The network

**B1. The weapon chooser, inside the aim and fire part.** One small network, the same for every weapon, reads his memory and
that weapon's row and gives one score per weapon. The scores of the weapons he owns are added to the old weapon key's scores.
It starts at zero, so the start save chooses as 3.0d's end.
- Because the same network scores every weapon, what it learns about reach against distance for lightning holds for the rail.
- **He chooses; the answer teaches** (owner: "A"). The chooser's scores are his odds. The simulator's difference (A1), for
  every weapon he owns on every frame, moves them: up for a weapon that would have dealt more than the one he held, down for
  one that would have dealt less. It is the weapon choice's learning signal and nothing else's; it is not added to his pay.
- **The usual pay still acts on the weapon choice, at a small share,** so the new signal leads and the long run is not lost.
- **Fallback, not built:** if he still leaves the rail in the bag, the choice is made from the estimates directly.

**B2. The order in a frame: weapon, body keys, turn and pitch, fire** (owner: "I move differently depending on my weapon").
The weapon is drawn first; the body keys' add reads the row of the weapon that will be in his hand, through weights that
start at zero.

**B3. Every weapon's row into his memory,** as new inputs at zero weight: all nine rows, a weapon he does not own reading "not
owned". He should always know what each weapon could do (owner on hiding them: "in general this *shouldn't* be the case"). It
lets his memory plan around a weapon over seconds, and feeds his body keys and his item choice. The start save still plays as
3.0d's end.

**B4. The 30 rocket and lead inputs go back to "launcher in hand",** as 3.0d learnt them. In 3.0d they were zero unless the
launcher was in his hand, and the network read them as "rockets in hand: lead the target, aim at the floor". 3.0e made them
live whenever he owned a launcher, about 60% of a game while he held lightning. The off-hand rocket facts now reach him
through the rocket's row (B1, B3), which carries no old meaning.

**B5. Two triggers: click and hold** (owner: "'click fire' is for single shot weapons like rail, rockets, sg. 'hold fire' is
for lg, mg and plasma").
- **Hold** (lightning, the machine guns, plasma): the fire score 3.0d learnt, with the per-weapon add. Beam on or off.
- **Click** (rail, rockets, shotgun, grenades): a trigger of its own. Its own score, not an add on the shared one; asked only
  on a frame the weapon can fire, masked otherwise; at the start it answers as 3.0d's fire score does.
- Each learns from A2 in its own terms. In 3.0e's end check he fired the rail with the crosshair off the point on 51% of
  shots, because its trigger was a small add on a "fire" score learnt on lightning.

**B6. The price of a weapon he does not own,** for his item choice (owner: "Good players own all three weapons *most* of the
time"). On every frame with the enemy in view: how much more the missing weapon would have dealt (A1) than his best owned one,
or zero, both as his brain's readout of A1 gives them, never the simulator's truth itself. A fading average, the last minute counting most, carried through his deaths and reset at a game's start. One input
per weapon to the item picker, starting at zero. Nothing pays him for a pickup and no target is lifted.

**B7. The randomness bonus on the weapon output is removed** (owner: "The counterfactual is a better way of handling the bonus
idea"). The bonus (weight 0.5) paid him to stay undecided between weapons so he would try them. With every weapon scored on
every frame he need not try one to learn about it. **Corrected 12-12 from Gemini's review, checked in the code:** the card had
said a pay charge of 0.02 per weapon change was live and would be removed. It has been zero all along: the charge is
multiplied by a weight that is 0 (`game/game_pay.py:42`, `COST_FIRE_W = 0.0` in `settings/game.toml`). The design session
described it from a comment, not the code path. The dead terms are deleted (rule 7). The only cost of a change is the game's
0.425 s. Changing weapon often is not a fault (owner: "there's no problem at all with changing weapons 28 times a minute").

**B8. Regularization** (owner: "Add the need for regularization because it seems that that was also a problem"). In 3.0e the
per-weapon layers paid no size cost and grew all run. Every new or per-weapon layer pays the part's size cost: the per-weapon
aim and trigger layers on the frames their weapon is in his hand (so the rail's layer is not shrunk while the rail is in the
bag), the click trigger, the chooser, the body keys' weight on the row.

**B9. The enemy's state feeds the weapon choice directly** (owner 12-12: "The enemy's state needs to feed into weapon choice
... enemy weapon in hands <--- crucial ... The idea being that your weapon choice is sort of a rock paper scissors game with
the opponent. I think this is a missing piece"). Today these facts reach the chooser only through his memory. The chooser reads
one block about the enemy, the same beside every weapon's row, every fact as his own senses give it (seen with his sight delay,
or believed):
- his believed health and armor;
- his believed distance, and his speed: toward or away from him, and across his view;
- seen now, and how long since he was;
- **the weapon in the enemy's hand,** as last seen, and how old that sighting is (crucial, in the owner's words);
- the enemy firing, as seen or heard; the height between them, and which of them is higher.
- **the enemy's weapons and their ammo, kept by his brain** (owner 12-12: "the brain absolutely should be keeping track of
  enemy weapons in possession and their ammo"). The teacher's brain already has part of this (`teacher/track.py`): the weapon
  in the enemy's hand, and which of six weapons he owns (rocket, rail, lightning, plasma, grenade, shotgun), both trained on
  the simulator's truth. It is widened to all nine weapons and given each one's ammo, from what he has seen and heard (the
  enemy holding, firing or taking a weapon; shots counted; the enemy's deaths).

**The enemy's weapons are rows of the same weapon knowledge** (owner: "All facts about the weapons should be able to be
referenced against the 'weapon knowledge' facts that we talked about before"). For each of the nine weapons one enemy row,
built from the same table as his own rows (`game/weapon_rows.py`): the weapon's fixed facts (damage a hit, seconds between
shots, reach, instant or a shell, splash), then the live facts from the enemy's side: believed in his possession, believed
ammo, in his hand as last seen and how old that is, **his own distance against that weapon's reach**. The chooser reads his
row and the enemy's rows through the same kind of layer, so "my rail reaches him; his lightning does not reach me; he has a
rail too" is three numbers from one table. His memory gets the enemy's rows as it gets his own (B3).

**More the brain keeps of the enemy** (owner 12-12: "more stats to the brain such as 'enemy is reloading' and 'enemy is changing
weapons' is also a good thing. These are beliefs but can easily be confirmed when seen in game"). Two more readouts trained on
the simulator's truth, each a live fact in the enemy's row of the weapon in his hand: **the enemy is reloading** (the seconds
until his weapon can fire again, from the shots he saw or heard and that weapon's time between shots) and **the enemy is
changing weapon** (the switch time running). Both can be checked against what he sees.

**A sweep of the brain's readouts for what the weapon choice still lacks** (owner 12-12: "do a quick sweep for any
additional missed brain readouts"; read from `teacher/track.py`, `track_z.py`, `ahead.py`, `control.py` and
`docs/design/BRAIN.md` section 5). The teacher's brain holds today: the enemy's place and velocity with spreads, his stack as
one band of health and armor together, the weapon in his hand, six owned weapons, the zone he is in, his speed and direction,
his place in 1, 2 and 4 s, what he is going for, when he next appears, the race for the mega and the red armor, "in control".
Missing for this card:
1. **What each of his own weapons would deal from here** (A1), as a readout from his own senses. The card uses A1 in two
   places where the simulator's truth must not reach him as it is: as an input to the chooser, and in the price of a missing
   weapon (B6). Both read this readout, never the truth. The truth is the lesson and the chooser's learning signal only.
2. **The enemy's weapons, all nine, and their ammo** (above); **reloading**; **changing weapon** (above).
3. **The enemy's health, his armor, and his total stack: all three** (owner 12-12: "armor and health apart AND total stack why
   not"). The teacher's band is the total alone; "a hit would kill" depends on the split by the game's armor rule. The total
   stays, and health and armor are read out apart beside it, as the meld's brain has them (`BRAIN.md`, W-083).
4. **The enemy has him in view, and is turned toward him,** while he cannot see the enemy. With the enemy's reach it says
   whether he is under fire he cannot answer.
5. **Who dies first within 5 s of a contact and the damage each way,** which the meld's brain lists. It is the long-run side
   of the weapon choice that A1's 1.5 s cannot see. A lesson only here; whether the chooser reads it is open.
All five are in 3.0f (owner 12-12: "yes, add those three"). Each is trained on the simulator's truth and reaches the chooser
through the enemy block; 3 and 4 are live facts there.

**Left for later, written down so it is not lost:**
- **A weapon inferred from a pad he finds empty that he did not take** (owner: "it fits the idea of the game log that we have
  for 3.1, so I think we can leave it to there, unless it's an easy fit for now"). Not built as a rule here. Part of it comes
  without building: the brain's readout of the enemy's weapons is trained on the truth and already reads which pads he has
  seen up or gone, so it can learn the inference where his inputs carry it. The full form belongs to 3.1's game log.
- **The enemy's competency with each weapon** (owner: "later we could add something like 'enemy competency with this weapon' per
  each slot, this is imprinting on the enemy behavior like I wanted to do. It could be learned through the course of a game").
  One more live fact in each enemy row: how well this enemy has used that weapon so far in this game (his hits and damage with
  it as seen and felt). Not in 3.0f; the enemy rows are where it goes.

What the learning signal does and does not carry of this: A1 scores the damage he would deal, which depends on where the enemy
is and how he moves, so the enemy's state shapes it. It does not score the damage he would take, because within 1.5 s that is
the same whichever weapon he holds. The part of "rock paper scissors" that is about what the enemy's weapon does to him over
the next seconds reaches the choice through these inputs and the usual pay's share (B1), not through A1.

**Accepted** (owner: "this is just something we accept"): a weapon's own aim layer learns only while it is in his hand. The
counterfactual teaches the choice and the trigger, not the aim.

**What this is not.** No pay for holding or choosing a weapon, no weapon taken away, no drill, nothing dealt to him, no
lesson on his hands.

### C. Decided 12-12, third round (W-157): more beliefs, more counterfactuals

**C1. More the brain keeps of the enemy** (owner: "he is chasing me, he is shooting at me ... he is going for mega/red armor").
The teacher's brain already reads out what the enemy is going for, over all his targets, as a lesson nothing reads
(`teacher/ahead.py`, `target`). From it: **he is coming for me, he is going for the mega, he is going for the red armor.** New:
**he is shooting at me** (his shots seen or heard, with "turned toward me" and the damage being taken). Also: **where the enemy
will be when a switch completes** (his believed distance in half a second against each weapon's reach, his rows and the
enemy's; the brain already predicts his place a second on); **"a shot now would hit", per weapon** (the trigger's side of the
worth readout); **the enemy is out of ammo, or nearly, for the weapon in his hand** (from the ammo belief).

**C2. One shared situation block, read by every part** (owner: "we need the GRU memory, but asking it to do *everything* in
terms of forcing him to use the right things is optimistic. So, let's audit for other places where we can nudge the GRU
memory with the 'right' output being also directly fed in"; decided W-158). One block holds the enemy block, his weapons' and
the enemy's rows in summary, and the brain's beliefs. Every part reads it through a layer of its own at zero weight: the body
keys, the weapon chooser, the aim, both triggers, the item choice. No part depends on his memory to pass a fact along. The
audit's six further facts, all in the block (owner: "yes to all"):
- **the aim:** the bearing to where the enemy is believed to be, and to where he will next appear (pre-aiming before he shows);
- **the body keys:** the nearest enemy shell, the seconds until it passes and on which side (dodging);
- **the body keys:** inside or outside the enemy's reach, and the enemy reloading (back off, or push while he cannot fire);
- **the trigger:** his ammo left for this weapon;
- **the item choice:** who reaches the mega and the red armor first (the brain's race readout, which nothing reads today);
- **the item choice, target "the enemy":** who dies first and by how much (C5).

**C3. The counterfactual teaches his item choice** (owner: "By 'penalizing' him for not having or using the rail at distance,
he *should* learn how to use it right?"; "let's press this further and fully utilize the counterfactual idea"). The damage a
missing weapon would have added in his fights (B6's price) is also a learning signal, for his item choice only: at each of his
target decisions a weapon's pad is credited by its price. **Ammo by the same sum:** a weapon with no ammo is a weapon he
lacks, so its ammo box carries the price. At a modest weight at first: A1 flatters a weapon he has not practised.

**C4. The aim is scored for every step he could have made** (owner: "we're basically doing a mini gradient descent problem
on the aim and fire network? I like this"; "Let's do it. This is a fantastic idea"). On a frame with a clear line to the
enemy, for an instant weapon: each of the 61 turn steps and 35 pitch steps is run through his real hand
(`game/game_hand.py` `hand_turn`, its inertia and limits) and the simulator says whether the shot would have hit. His turn
and pitch odds are moved toward the steps that hit. He still sees the enemy late and aims with a human hand; only the judging
uses the truth, as all his pay does. Decided W-158:
- **A click weapon is judged only on a frame it can fire;** between shots the usual pay steers the view.
- **Each step is judged with the same hand noise he actually drew that frame,** so the answer is about his choice, not his luck.
- **Full-speed turns and view jitter are alarm lines only,** no new penalty (owner: "these are just alarms right? I would
  expect the gradient descent on the aim should somewhat correct this").
- Recommended, the owner's word awaited after an explanation: rockets and plasma left out of the aim counterfactual for now
  (they keep the weapon's and the trigger's); the counterfactual leads on frames with a clear line and the usual pay alone
  steers the view on every other frame.

**C5. "You were this close to finishing the fight"** (owner: "I think this is a great idea ... This kind of learning is exactly
what I keep sort of forgetting we can do. let's try to exploit it more"). At a fight's end the simulator knows the margin: the
stack the winner had left. Decided W-158:
- **A ledger of every fight, as a readout:** for each fight he lost or failed to finish, the margin beside what the
  counterfactuals count for that same fight: damage lost to the wrong weapon, to shots not taken or wasted, to the aim, to a
  weapon he did not own. It says what cost him the fight. Sums only.
- **The stack he was short by teaches his item choice.** "With 40 more armor I would have won that" is arithmetic on what
  happened. A fading average of it is the price of armor and health: an input to his item choice and a learning signal for
  those targets, as the price of a missing weapon is (C3). At a modest weight.
- **The brain predicts the margin at a fight's start,** not only who dies first. It is the fact "fight or leave" turns on.
- **Later, not in 3.0f** (owner: "it's a good idea but let's keep it for later. this is basically a focal loss kind of idea"):
  a counterfactual counting for more in a fight it would have decided.

## The stretch item: fight or leave, by playing both out

Owner: "write the fight or leave as a stretch item now, i think some experimentation to see how well it actually works would
be warranted."

- The weapon and the trigger can be scored exactly because the other choice changes nothing else. "Fight or leave" changes the
  whole game after it, so the simulator has to copy the game at the moment of the choice and play both options forward for a
  few seconds, he and the enemy each choosing as they would.
- **A measurement first, on saved games, not part of this run's pass mark:** how much the two branches differ, how much the
  answer moves when a branch is played again with other dice, how many seconds forward are needed, what it costs.
- Used as a learning signal only if the answer is steady. It would feed the choice of "the enemy" as his target against
  leaving. Item and position choices stay with the meld.

## Before the start

- **The start save against 3.0d's end, 200 games: level.** With the floor, the lift and the rocket inputs as 3.0d's, and
  every new weight at zero, it should play as 3.0d's end apart from the thin-line senses, the masks and the removed bonus.
  This replaces the ablation that was stopped before 3.0e.
- Rule 20's three tests.

## What it should show (levels to be set with the owner before a go)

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

## Hand-set or assumed, and what would show each wrong

| Hand-set or assumed | Shown wrong by |
|---|---|
| He would aim another weapon as well as the one in his hand (A1) | He switches to a weapon on the counterfactual's word and hits far less with it than it said: the real damage after a switch against the estimate |
| A window of 1.5 s | He never holds a weapon for a shot that is coming later (a rail kept out at range): the usual pay's share is too small or the window too short |
| The small share of the usual pay on the weapon choice | At 0 the choice is short-sighted; too large and lightning's loop returns: lightning's share of time in hand does not move |
| The chooser adds to the old weapon key's scores | The old scores' "no press" outweighs it and the choice does not move though the signal is strong: then the old scores are faded out |
| The click trigger starts as 3.0d's fire score | Rail's off-the-point share does not fall |
| The size cost's weight (the part's 0.01) | The layers still grow all run, with more frames at full turn speed or more view jitter than 3.0d's end; or the layers do not learn |
| The price's fading average, a minute | His ownership does not move though the price is large; or it chases one bad fight |
| All nine rows into his memory at zero weight | The start check is not level |
| The switch charge and the randomness bonus removed | His weapon odds collapse onto one weapon in the first updates before the chooser has learnt |
| The shell for projectiles flies as the game's own | Its hits do not match real rockets fired from the same aim |
| The enemy's weapon as last seen, with its age (B9) | His choice does not differ by the enemy's weapon at the same distance: weapon in hand by the enemy's weapon, as a readout |

## Weaknesses, unasked

- **This does not make the rail a good choice in the open.** Standing in the open during a 1.5 s reload against lightning
  loses, and his movement still walks him into the open. Rail from cover with an exit is position, which is the meld's. The
  owner expects this ("*some* of that diversity will only be rewarded properly through strategy").
- **The counterfactual sees 1.5 s.** It cannot value keeping a weapon out for what is coming.
- **It assumes the enemy would have done the same** had he held another weapon. Over 1.5 s that is nearly true; it is not
  true of an enemy who retreats from a rail.
- **Rockets lean on an aim he has practised less,** and their off-hand aim does not train.
- **It is built on the old stack,** which leaves at the meld. The simulator's side (A1, A2, the rows) carries over; the
  chooser, the triggers and the wiring are rebuilt there.
- **Many things open together** (the owner's rule: changes proposed as a unit open together). If it fails, the start check and
  the readouts above are what separate the start from the idea.
- **Gemini's post mortem of 3.0e recommends no 3.0f** and going to the meld (`docs/runs/3.0e/GEMINI_POSTMORTEM.md`). The owner
  disagrees: the weapon choice inside the aim and fire mechanism has to exist in the teacher first.

## Research check

- Scoring an action by what the other actions would have paid, from a simulator that can replay the moment, is the idea behind
  counterfactual baselines in multi-agent learning (COMA) and "all-action" policy gradients; AlphaStar scored its choice among
  candidates with one shared scorer, as B1 does over weapons. None of them is copied; the form here is the owner's.
- `docs/research/DUEL_STRATEGY.md` 1.11: lightning at middle range, rockets up close and against runners, rail from range and
  as the comeback weapon; "71% [LG] usage is not healthy"; rail spots need a safe position and an exit.

## Open

1. The run's length, the checks' plan, the levels in "What it should show".
2. The share of the usual pay on the weapon choice (B1) and whether the size cost's weight stays 0.01 (B8): both hand-set
   above.
3. "What the monitoring session reads": written with the build, when the readouts' names exist.
4. The review by Gemini.

## Record

- 2026-12-12: W-142 (ownership), W-143 (the drill rejected), W-145 (the idea), W-146 and W-147 (the outline, Gemini's post
  mortem read), W-148 and W-149 (the network read; the decisions), W-150 (this card), W-157 and W-158 (section C; B7 corrected); W-151 to W-156 (B9: the enemy's state into the weapon choice; his weapons and ammo kept by the brain, as rows of the same weapon knowledge).
