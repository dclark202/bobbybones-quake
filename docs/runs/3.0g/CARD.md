# 3.0g: the card

**Status: decided with the owner 2026-12-14 (`WORKLOG.csv` W-198); being built (the second build, `BUILD.md`'s last section); not
started.** This card replaces the card of 12-13, which the test run and two reviews overtook. The test run (W-196, 40 updates,
the night of 12-13) is not this run: this is the actual 3.0g (the owner: "100 updates overnight (12 hrs), the 'actual' 3.0g").
The start waits for the owner's word.

## The aim, in the owner's words

- "LG is the best weapon in the game, by far. But we want him to use at least the main three. The people playing him agree:
  his weapon usage is not conditionally correct."
- "it's not clear/possible to correctly 'pay' for rocket knockback, so the right way to get that signal into him is by letting
  him actually experience each of the three and learn for himself their value."
- "Anything we're paying this way has to be able to 'let the game play out' with the choices made, learn from them, and pay
  accordingly."
- "I've already seen that he *can* learn how to use these weapons fairly easily. It's just a matter of stubbornnness."
- On a copy keeping him on the given weapon: "it's not really a lock, I'm viewing things in counterfactual world as somewhat
  special. We're trying to tell him 'HERES WHAT ROCKETS WOULD DO DUMMY' which might need to be a bit crude to get over the
  initial hump."
- On a copy that strips his other weapons: "he should also be learning to use combos."
- On the click weapons: "*bad* players will fire their rockets and rail as soon as the reload is over. A good player will
  pick the right time."
- On fetching weapons: "the inverted pay is fine and simple, but I think we need a stronger signal to get him to actually
  learn to pick up the weapons."

## What the test run showed (W-196, W-197)

Checks against 3.0d's end, 200 games each from update 20:

| Update | Record | Win | Lightning hit | Mega share | Red share | All three loaded |
|---|---|---|---|---|---|---|
| 5 (100 games) | 60-40 | 60.0% | 0.440 | 0.541 | 0.412 | 0.085 |
| 10 (100 games) | 73-27 | 73.0% | 0.465 | 0.556 | 0.426 | 0.079 |
| 20 | 170-30 | 85.0% | 0.486 | 0.562 | 0.469 | 0.089 |
| 24 | 171-29 | 85.5% | 0.478 | 0.584 | 0.484 | 0.077 |
| 30 | 146-54 | 73.0% | 0.462 | 0.496 | 0.413 | 0.071 |
| 36 | 119-81 | 59.5% | 0.456 | 0.462 | 0.362 | 0.058 |
| 40 | 109-91 | 54.5% | 0.448 | 0.435 | 0.341 | 0.048 |

Updates 20 and 40 repeat on other dice (176-24, 120-80).

- **The machinery works.** 40 updates at 7,100 steps a second, no crash, no copy refused; the copy is exact on the CPU and on
  the card; the learner's numbers match the played ones.
- **The aim label is the gain to update 24.** Lightning's hit rate 0.42 (3.0d's) to 0.486.
- **The fall after update 24 was items, from two faults.** The item picker and the fight lever learnt on copy frames, which are
  all fights: his target was the enemy 5.5% of frames at update 1 and 23% at update 40, and mega and red went to the enemy
  (contacts he began ahead on stack for each begun behind: 1.44 to 0.80). Read in `teacher/head2_train.py` (the item picker's
  trace does not stop at a copy's end) and `teacher/train/rollout30.py:106` (the fight lever takes events from copy and idle slots).
- **Weapon copies taught nothing.** He left a given weapon he owned within 1 s in 93% to 97% of copies, after 5 to 6 frames, so
  every copy measured two switch times of lost lightning (the options' values sat 0.11 to 0.21 below the real one's, about
  0.85 s of lightning damage). Rail in hand 0.1% to 0.5% in every check.
- **The lesson from copies had no bound that worked.** Its gate watched only his usual choice. The rows for the rocket, rail and
  lightning keys grew 6.3 to 21.8 and the chooser's last layer 0 to 11.1; unowned weapons were pushed down on frames where he
  could not press them.
- **The aim label's bounds misfired.** The budget shut it off on one minibatch's reading (from update 22 in every update, at
  about a third of the way through), while the pull toward the start kept running and nothing held the policy's own turn and
  pitch rows or the fire add: lightning's hit rate 0.486 to 0.448.
- **Strafe copies did nothing:** the options' values within 0.008 of each other all run; damage taken a second under the
  enemy's lightning 115 to 116 throughout. His strafe keys in a fight are set by the movement network's add (39.8 against 0.018).
- **He does not fetch the weapons he lacks.** A third main weapon in 0.07 to 0.14 pickups a player-minute; about 90% of trips to
  a target abandoned (he re-decides his target about 5 times a second); the price input read below zero for rail and rockets all
  run; the item picker has no fact for "that weapon's pad is up".
- **The assumption the failures shared:** that a short copy of a fight may teach every part of him. It may teach the hands and
  the critic. The head (where to go, what to fetch) learns from real matches.

## From where

**From 3.0d's end**, made 3.0g-shaped again by `teacher/train/make_start_30g.py` (the item picker gains inputs, so the start save
of the test run is not reused). Nothing of the test run's training is carried: its saves at updates 20 and 24 already hold the
rows pushed against rockets and rail. The control is 3.0d's end.

## Kept, as built and proven in the test run

- Copies of the game played on: a real match's whole state copied into a spare match of its worker, the same dice, both networks
  playing on; the real match alone continues; the copy's frames are training play; a third of each worker's matches are copy slots.
- Each match's dice are its own (a match plays the same frames whatever plays beside it).
- The critic that sees the truth, in training only, valuing each copy's end.
- The aim label for the instant weapons (lightning, rail, machine guns, shotgun, gauntlet), scored against the box the real
  shot tests.
- The network parts kept from 3.0f: the side tables, the weapon chooser, the every-frame part, the click trigger.

## The changes

### 1. The head learns from real matches only

The target output, the item picker (its policy and its value) and the fight lever take frames of real matches only. A copy's
end stops the item picker's trace, the look-ahead labels and the fight lever's windows as a round's end does. Idle copy slots
feed nothing. The copies still play with every part; only the learning is cut.

### 2. Weapon copies show the weapon used

- **The given weapon stays in his hand until its first shot.** Then he is free, to keep it or to switch (a rail shot then
  lightning is a combo he can play in the copy). If the enemy goes out of sight for 0.5 s he is also freed, but only after he
  has seen the enemy once in that copy. The release point is a setting ("first shot" or "the weapon is up").
- This exists only inside copies. Nothing of it is in a real match, a check or the server. The owner's exception: a copy is a
  special place (W-198).
- **The lesson covers the staying, not only the pressing.** Where an owned weapon's copy beat the real match, the credit is
  spread over the frames he was kept on it, so in a real fight he learns to finish the switch he started.
- **Moments:** about 40% before contact (he believes the enemy near and recent, not in view), so a switch can finish behind
  cover; in-view moments are weighted to beyond lightning's reach.
- **An unowned weapon** put in his hands is experience, feeds the critic and the price, and takes no part in the key's lesson.
- Only lightning, rail and rockets are ever given; he keeps all his weapons in a copy.

### 3. The lesson from copies, bounded

At the real match's frame, each played option's score moves by its advantage (its value less the played options' average under
his chances), centred over the options, with:
- each option stopped on its own chance ratio, up and down, at 20% an update;
- a losing option's lesson fading once its chance is under 1%;
- the weapon lesson reaching the chooser only and the fire lesson the click part only;
- **the policy's old weapon-key rows frozen.** All weapon learning is the chooser's, under its pull toward zero (the owner:
  "they stay separate and get added with regularization").
- Nothing until the critic explains 0.60 of the short return on held-out matches.

### 4. Click-fire copies stay; strafe copies are out

- Click fire (fire / does not fire, one frame, played on 1.5 s) stays, at most 0.20 of copy frames. In the test run he fired a
  rocket every 4.0 s with rockets in hand against a 0.8 s reload, and a rail every 4.6 s against 1.5 s.
- Strafe copies are switched off for this run and return in 3.1, when his movement is one network's.

### 5. The critic sees the shells

Projectiles in flight and dropped weapons are added to what the critic reads (a rocket in the air at a copy's end was invisible
to it); whole matches are held out to read its error; it learns before it values on the first update.

### 6. The aim label's bounds, mended

- The budget is read on the update's running mean, not on one minibatch.
- The pull toward the start runs only while the label runs.
- The policy's own turn and pitch rows and the fire add's layers are anchored to their start.
- The cap on his memory is split: the aim label at half the usual pay's, the lesson from copies at a quarter.
- The learning rate and the budgets' sizes are unchanged.

### 7. Fetching the weapons he lacks

- **He is shown the fact:** for rockets, rail and lightning, "the pad is believed up" and "seconds until it is back", from his
  own sight and hearing, as he has for the armors.
- **The price is mended** (faded only in fights so it lasts to the next item choice; moments with no main weapon counted) and
  fed by the unowned-weapon copies. It stays an input.
- **The item picker is freed:** its anchor to the start and the decay on the layer that reads these facts are removed; the slow
  plan's floor on a rarely chosen target goes from 0.01 to 0.05.
- **The pickup pay is inverted:** 0.12 for the first main weapon in a life, 0.16 for the second, 0.20 for the third (it was
  0.10, 0.06, 0.05). Once per weapon per life, nothing for one he holds, the enemy loses as much.
- **The pickup pay is spread over the trip,** as the judge already does for the mega and the red armor. Each frame pays the
  change in (his chance of reaching the pad before the enemy) x (the weapon's worth), and the pickup pays the rest. The total
  is unchanged; going there and turning back pays nothing. The worth is the pickup pay, or what the unowned-weapon copies
  measured the weapon to be worth in a fight when that is larger. The simulator's truth is in the pay only.
- Pickup copies are not built. They are the next step if rail ownership on the side-room maps has not moved by update 20.

### 8. Deleted (rule 7)

The four-dice test (it returns with strafe in 3.1); the pays that sit at zero in the settings file (`RAIL_PICK_PAY`, `STACK_PAY`
and its parts, `ITEM_REWARD`), with their code, unless something live reads them.

## The run

100 updates or 12 hours, whichever comes first (about 7 minutes an update in the test run). Checks against 3.0d's end: 100
games at updates 5 and 10, 200 games every 20 updates (rule 21). The run changes the game's pay (the pickup pay), so each check
is also read in the start's own game and with each seat under its own settings.

## What it should show

| In the checks against 3.0d's end | The test run | Wanted |
|---|---|---|
| Record | 85% at updates 20 and 24, 54.5% at 40 | not under 40% at any check (rule 18); no fall after update 20 |
| Mega and red armour share | 0.56, 0.47 at update 20; 0.44, 0.34 at 40 | at least 0.50 and 0.40 at every check |
| Contacts begun ahead for each begun behind | 1.48 at update 20; 0.80 at 40 | at least 1.15 |
| Lightning's hit rate | 0.465 at update 10, 0.486 at 20, 0.448 at 40 | 0.465 by 10, 0.48 by 20, held to 100 |
| Rail in hand; rail shots a minute owning it | 0.1% to 0.5%; 0.13 to 0.69 | at least 1.5%; at least 1.2, by update 10 |
| Owning all three, loaded | 0.05 to 0.09 | at least 0.18 by update 10, 0.35 by 20 |
| Third main weapon, pickups a player-minute (training) | 0.07 to 0.14 | at least 0.35 by update 10 |

## Hand-set or assumed, and what would show each wrong

| Value | Set to | Shown wrong if |
|---|---|---|
| The given weapon kept until | its first shot | The median he is kept exceeds 1.5 s for a weapon (he does not fire it): set to "the weapon is up" |
| Moments before contact | 40% of weapon moments | Their copies' values sit below the real one's as the in-view ones did |
| Each option's gate | 20% an update | Gated on most moments, or the chooser's scores still run away |
| The losing option's floor | 1% chance | Rail and rockets stay pressed under 1 in 1,000 with their copies winning |
| The chooser's pull; the anchors on turn, pitch and the fire add | 0.2; the builder's values, reported | A pulled part's distance from start grows all run, or lightning's hit rate does not rise |
| The memory caps | 0.5 (aim), 0.25 (copies) | Capped on most minibatches |
| The critic's mark | 0.60 of the short return | Not passed by update 5 |
| The pickup pay | 0.12, 0.16, 0.20 | Mega share under 0.50 or red under 0.40: weapon trips are taking the big items |
| The slow plan's floor | 0.05 | His target changes rise and trips reached fall |
| A weapon's worth in the trip's pay | the larger of the pickup pay and the copies' measure | The third weapon's pickups rise while rail shots a minute owning it stay under 0.4: he fetches and does not use |
| Copy slots' share; click fire's share | one third; at most 0.20 | Check records fall while the copies' own numbers look right |
| The aim budgets | twice 3.0d's 90th-percentile move | Stopped before half the update on most updates with the running mean |
| The enemy out of view that frees a kept weapon (`g30_keep_sight`) | 20 frames (0.5 s), counted once he has seen him in the copy | Most kept weapons freed by sight before their first shot (`d30g.copies.kept.<w>.released.sight` over `.shot`): the copies show no shot of the weapon |
| The share of weapon moments before contact (`g30_weapon_precontact`) | 0.4 | The before-contact share falls short of 0.4 (`d30g.copies.weapon_class.before_contact`), or their copies' values sit below the real one's |
| Before contact (`g30_pre_recent`, `g30_pre_near`) | he noticed or heard the enemy within 80 frames (2 s) and believes him within 900 units | Before-contact copies mostly end with the enemy never seen in them (kept to the copy's end: `released.end`) |
| In-view moments beyond lightning's reach (`g30_weapon_far`) | 3 times as readily | Beyond-reach moments stay a small share of the in-view ones (`d30g.copies.weapon_class.in_view_beyond`), or rail and rockets never beat the real play there (`d30g.options.weapon.by_class.in_view_beyond.rg_less_real`, `rl_less_real`) |
| A weapon's worth in the trip's pay at most (`BIG_TRIP_CAP`) | 0.30 | W at the cap for a weapon (`d30g.trip.worth.<w>.W_lacking`) while mega or red share falls: too large a worth; or the measure far above it while pickups do not move |
| The gift copies' measure kept each update (`g30_trip_keep`) | 0.8 (about the last five updates) | The measure swings by more than its own size from update to update (`d30g.trip.worth.<w>.measure`) |
| "In a fight", where the price is fed and faded | alive with the enemy in view | The price input stays at zero on his frames lacking the weapon after the critic's mark (`d30g.trip.price.<w>.mean`): too few fight frames to feed it |

## Weaknesses, unasked

- **The trip's pay is pay for heading to an item.** It adds nothing in total and chooses nothing for him, but it is the kind of
  pay that made him take the mega 56% of the time. Too large a worth and he runs items. The alarms above are the guard.
- **It judges a trip by travel times.** It cannot foresee a pad that is a trap; he learns that only from the damage he takes there.
- **"Until the first shot" may last most of a copy** while he still hesitates to fire. Such copies hold no combos. The click-fire
  copies are meant to cure the hesitation; the setting is the fallback.
- **Owning is not using.** The pay can fill his kit before the copies have taught him to use it. Rail and rockets in hand and
  their shots, not ownership, show the copies worked.
- **A weapon's value is at his present skill with it,** and rocket aim has no label.
- **He learns to beat his own play.** The enemy in a copy is his own network or a league save.
- **Many bounds are hand-set at once** (the table above). Each is a setting; none was tuned on a run.
- **The 85% may flatter.** His saves play with newer per-player settings than 3.0d's end does, and the save after two small
  updates was already 56%. The pre-start plays the start itself against 3.0d's end, both ways, to measure it.
- **The fall after update 24 was diagnosed from the code and the trend, not split by measurement.** If item control slides again
  with the head on real matches only, the diagnosis was incomplete.

## Research check

- Branching a simulator from saved states with common random numbers to score actions not taken: the "vine" procedure of TRPO
  (Schulman et al., 2015).
- Moving each option's score by its advantage is the tabular natural policy gradient (Kakade, 2001; Agarwal et al., 2021); on a
  shared network it needs the per-option bound, which the test run lacked (Gemini's run review, question 4).
- Pay spread over a trip as the change of a potential leaves the best policy unchanged (Ng, Harada and Russell, 1999).
- Both of Gemini's reviews of the test run (`GEMINI_RUN_REVIEW.md`, `GEMINI_PICKUP_REVIEW.md`, local, untracked); the design
  session checked their main claims in the code and records before adopting them (W-198).

## Departures from `PRINCIPLES.md` and the rules

- **Rule 33 and principle 7:** inside a copy the given weapon is kept until its first shot. The owner's exception for copies.
- **6.1 (starts at exactly zero):** the lesson from copies acts from the update the critic passes its mark; it adds no part.
- **A pay that uses the truth:** the trip's pay reads both players' travel times and the pad's true state, as the judge's item
  part already does.
- **`DEVIATIONS.md` 31:** a kept weapon is also freed when the game itself takes it (out of his hand or out of ammo with no shot), a
  release the build adds to the three asked for.
- **`DEVIATIONS.md` 32:** the trip's chance (the judge's) does not fall back to where it began when the pad goes down, so a trip to a pad
  the enemy took keeps part of its pay.

## What the monitoring session reads

Per update in `metrics.jsonl` (the paths are in `tools.toml`, checked against the pre-start's two updates):
- **The head:** his target's shares (the enemy, mega, red, each weapon pad); the item picker's and the lever's enemy scores;
  trips reached and abandoned; main-weapon pickups a player-minute by order.
- **Weapon copies:** moments sampled and credited by kind; how long he was kept on the given weapon, by weapon and owned or
  not; the options' values against the real one's, by before contact / in view / beyond lightning's reach.
- **The lesson from copies:** its size against the usual pay's; the gated and floored shares; the chooser's spread and its
  distance from zero; the old weapon rows' distance from the start (0).
- **The critic:** explained share on held-out matches; the update its mark was passed.
- **The aim label:** the update's running move on turn and pitch; where it stopped; both memory caps, before and after.
- **Fetching:** the price by weapon; the trip's pay a player-minute; owning each of the three loaded.
- **Weapons:** in hand by distance; rail and rocket shots a minute owning them and in hand; hit rates.

Per check: the record and by map; mega and red shares; contacts begun ahead against behind; lightning's hit rate; rail and
rockets in hand and their shots; owning all three loaded.

## Record

`WORKLOG.csv`: W-184 and W-186 (the first card), W-188 to W-195 (the first build), W-196 (the test run), W-197 (its diagnosis),
W-198 (the decisions, in the owner's words). The build plan: `BUILD.md` beside this file.
