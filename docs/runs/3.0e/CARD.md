# 3.0e: the card

**Status 2026-12-11: changes 1 to 18 are built and committed (`253d1b47`, `e4471273`; change 18 with its points 5 and 6 and the clock
of 120 updates: W-126). Nothing is started.** Its tests are green (W-126); the "off = identical" replay, the dry run, two updates
at full size and the start save's 200-game check wait for the design session and the owner's word. Gemini's second review (`GEMINI_REVIEW_2.md`, untracked) is tested and taken in (W-125); change 18 as written here is the final design.

## The aim, in the owner's words

He plays one weapon: 93.5% of 3.0d's frags are lightning, 4.0% rockets, 0.08% rail (3.0d's end comparison, each seat under its
own settings; `docs/runs/3.0d/end_compare/own_hands/check.json`, read by Gemini in `docs/design/UNHOLY_TRIO.md`, not measured again).

The owner, 12-11: "The idea is to null out the LG and downweight it so the other weapons get a chance to get play. Then we bring it
back in and hope that what he learned about other weapons sticks. The problem is in the structure of the aim and fire network. He
needs to have the exact weapon in hand fed into him ... your aim and firing sense is *very* different when using LG vs. rail vs.
rockets vs any of the other weapons."

So 3.0e does three things at once:

- **A. It takes lightning away for a while** (changes 1 to 3): half his games have none, and what lightning pays is cut. Both
  fade back to the real game on the clock.
- **B. It removes what held the other weapons down** (changes 4, 5, 8, 15, 16, 17): faults and spirals in his weapon key and
  his targets.
- **C. It gives him what each weapon needs** (changes 6, 7, 9 to 14, 18): the facts as direct inputs, and an aim and a trigger
  that know which weapon they are firing.

From 3.0d's end, 3.0c's network shape, the trainer in `teacher/train/`. 120 updates (owner 12-11: "100 is good, 120 is also fine"). The meld's teacher is then 3.0e's end.

## A. Lightning out, then back

| | Change | Detail | For |
|---|---|---|---|
| 1 | **Games without lightning and plasma** | In half of his games the lightning gun and the plasma gun, their pads and their ammo boxes do not exist for either seat. Drawn once a round. A start from a recorded moment has the two taken from both players before anything reads their weapons. Nothing is dealt: he spawns with the machine gun and gauntlet and fetches the rest. No flag: his inputs, targets and beliefs show the pads as a map without them does (proved equal to the map with those entities removed, two maps, 1,500 frames). One new input, "nearest lightning gun: exists", 0 in such a game (without it an absent pad read the same as standing on the pad). The grenade launcher and shotgun stay. Owner: "we just need to null the weapon. It's basically weapon dropout on training batches" | Rail and rockets get whole games of his own choices |
| 2 | **Lightning damage he deals pays 0.25** | Dealt only (owner, W-121): lightning damage taken costs what any enemy point costs, so dodging lightning keeps its full weight and an even lightning trade loses pay for both. Frag pay and win pay untouched. Measured (W-119): the win judge also pays each point of damage dealt, about 0.007 a point for a lightning tick beside the damage pay's 0.005, and is not cut. So 0.25 cuts lightning's credit on the frame by about a third: about 0.43 a second against rockets' 0.48 to 0.54 and rail's 0.29 at his hit rates | Lightning's steady stream of credit no longer drowns a weapon that pays once in 1.5 s |
| 3 | **Fixed opponents that never take lightning or plasma** | His saves at run-updates 20 and 40 are kept as league opponents whose own saved setting says the two do not exist for them. Once one is kept it is the league's opponent in 40% of updates (the league is half his matches: 20% of his matches) | Opponents that keep playing rail and rockets after 1 and 2 have faded. They do not punish lightning: they leave its pad free. The only part of A that stays to the end |

**Not in 3.0e:** rail damage at double pay (owner 12-11: "I don't think we need rail at double pay"); instagib games (owner, W-120:
the next trial if this does not bring out rail).

## B. What held the other weapons down

| | Change | Detail | For |
|---|---|---|---|
| 4 | **Weapon keys he cannot use are masked** | A weapon he does not own, or owns with no ammo, cannot be drawn. In 3.0d a draw of one counted as a key press, restarted the weapon keys' 100 ms hold and was thrown away, and the entropy pay (0.5 on the weapon output) paid him to draw it. Read from his own inputs; one function for training, the checks and the server | A real switch is no longer blocked by a ghost press |
| 5 | **The decay on the weapon-key rows is off** | Every training step shrank the weapon-key rows of his output layer (left from 1.5a) but not the biases, where "keep" is largest | Switching by situation is not worn down against "keep" |
| 8 | **His own splash costs what an enemy hit costs** | A point of own splash cost 1.0, a point of enemy damage 0.9. Both 0.9 now | No surcharge on close rockets |
| 15 | **The pull's floor from 0.01 to 0.1** | The pull adds 2 x log(max(forecast, floor)) to each target's score, where the forecast is his own predicted target 2 s ahead. A target he rarely picks was pushed down by up to 9.2, so he picked it less still. Now at most 4.6. Measured on 3.0d's end (7,466 readings): the pull added -8.1 to the rail pad against his own score of -3.5; -6.1 to the rocket pad; -4.8 to the lightning pad. Each save plays under its own floor in training, the checks and the server (3.0d's end keeps 0.01) | The spiral on rare targets is gone; the pull still steadies him among the targets he commonly holds |
| 16 | **No decay on his target rows** | The step no longer shrinks the rows that score his targets (the same fault as 5). The setting still shrinks the fight lever's net and the forecast's | A target chosen by situation is not worn down every step |
| 19 | **A target that leads nowhere for the whole round cannot be chosen** (added 12-11 after the start, W-138) | The run's first four updates: in games without lightning his target was "the lightning gun" on 91.6% rising to 97.1% of his target readings, his target changes fell from 14.9 to 3.7 a minute, and the machine gun was in his hand 72% of the time. That target led nowhere there, and its way's input read 0, which on every map he trained on meant "standing on the lightning pad". Now every target that leads nowhere for him for the whole round scores "never": a kind of item the map has not (the railgun on Lost World, the second yellow armor on five maps), the lightning gun where it does not exist for him, a holding place the map has not. The game works out which targets these are, the same way it finds where a target leads, and sends that beside his inputs each frame: his inputs carry it for the railgun and the lightning gun but not for the second yellow armor. A taken item that comes back, "none" and "the enemy" are never masked. Each save plays its own setting (ABSENT_TARGET_MASK; 3.0d's end and older saves play without it). One function for the draw, the learner, the item picker's own lesson, the checks and the server. Found while building it: the item picker's own lesson never had the holding places masked (since 3.0d). On real frames they held 22% of its target odds on average, and on 36% of frames its ratio at the played weights fell outside the clip. That is fixed by the same function | He goes for rail and rockets in those games instead of standing on a pad that is not there |
| 17 | **The rail pad's target lifted once in the start save** | One bias raised by 1.90, so the rail pad's own score equals the rocket pad's (-3.50 to -1.61). Only that number differs in his start save; pay moves it from there. He never chose the rail pad on Battleforged, Campgrounds, Furious Heights and Toxicity | Rail starts as a target he can choose. Hand-set by the design session |

## C. What each weapon needs

**Facts as direct inputs (owner: "anything else that seems like a structural hindrance to using weapons beyond LG should just be
given explicitly"). His inputs go from 907 to 918.**

| | Change | Detail |
|---|---|---|
| 6, 12 | **Rocket inputs and rocket lead live whenever he owns a loaded launcher** | 24 inputs (where a rocket along his view bursts, its splash on the enemy, the floor and wall points by him) and 6 (the lead point, the flight time). In 3.0d only with the launcher in hand. Plasma keeps its own lead while in hand |
| 7 | **The enemy inside lightning's 768 reach; his believed health; his believed armor** | The last two the game already kept from his senses (his own hits, pain sounds, pickups seen or heard) and gave him only as one capped number |
| 11 | **Seconds until rockets, rail and lightning could each fire if chosen now** | In hand: its reload left. Not in hand: max(the reload left on the weapon in hand, the last shot's own reload + the 425 ms switch), as the game switches. "Not usable" when not owned or empty |
| 13 | **"A rail would kill him", "a direct rocket would kill him"** | From the believed stack by the game's own armor rule (armor takes at most two thirds of a hit) |
| 14 | **His view's final turn on the frame before** | What his view truly turned by, after the hand's second stage, its noise and the mouse pad; the newest there is when he chooses. He was given only the first stage. The input is renamed to say "the frame before" (the review, F-14) |
| 9, 10 | **Instant shots, and his senses, trace a thin line** | W-105, built for 3.1. Shots: one rule for every seat. Senses: on for him; 3.0d's end and older saves keep the 2-unit box |

### 18. The weapon row: an aim and a trigger that know the weapon (decided 12-11, built 12-11: W-126)

**The fault, from the code** (`teacher/train/move_aim.py`, `teacher/torch_policy.py`). One memory scores 13 outputs. The only chain
is 3.0d's: body keys, then turn and pitch (reading the keys that will play), then fire (reading those and the turn just rolled).
The weapon key is rolled apart and feeds nothing. There is one aim and one trigger for every weapon; they can tell weapons apart
only through nine "holding" flags in the memory, and those flip a frame after he presses the key. 93% of his firing is lightning,
so the shared trigger has learnt "hold and track". When he holds rail the same habit fires it off target, he is locked out for
1.9 s, and he learns that rail loses.

**The design.**

1. **The order inside a frame becomes:** body keys, then the weapon key, then turn and pitch, then fire. The turn, the pitch
   and the trigger read what will play of the body keys and the weapon key, by the game's own finger code (a weapon key in its
   100 ms hold plays as "none"; a seat waiting to respawn keeps its weapon). This is 3.1's order (`docs/design/HANDS.md`
   section 4). In 3.0e the weapon key itself stays scored from the memory alone (it does not read the body keys), and the order
   of the random draws is kept, so the replay test still holds.
2. **The weapon row.** For the weapon that will be in his hand this frame, the aim and trigger parts read one row of facts:

   | Half | Facts |
   |---|---|
   | Fixed, from the game's own weapon tables | damage a hit; seconds between shots; instant or projectile; flight time per 1,000 units (0 for instant); reach; spread; pellets; splash radius; whether it arcs |
   | Live, this frame | seconds until it can fire; ammo; the enemy's distance against its reach; flight time to him now; crosshair error to this weapon's aim point (his seen place for an instant weapon, the lead point for a projectile; for a splash weapon the floor point by him as well, both given, the choice his); crosshair on that point; a hit would kill |

   The live facts are from his own senses and inventory, as old as his sight where they depend on the enemy (rule 12).
   From the review (W-125), in the row as well: "the aim point is known" and "the floor point is known" (an unseen enemy read
   as error 0, the same as dead on target); the reach of rockets, grenades and plasma as their real travel limit (the game's
   reach table holds 0 for them); the gauntlet as always loaded; the shotgun's expected damage at this distance; the risk of
   his own splash (a wall or floor closer than the splash radius along his aim); the knockback. The floor point is the
   rocket's only: plasma is never aimed at the floor and grenades keep their arc inputs. "Crosshair on the point" counts only
   inside the weapon's reach.
3. **How it is read.** The aim part and the trigger part each read the memory, the keys that will play and the row through their
   shared hidden layer (the row's new columns start at zero). Each then gets a final layer of its own per weapon, added to the
   shared one and starting at zero. So play at update 0 is unchanged.
4. **The per-weapon final layer also reads the row directly, and pays no size cost** (the review, F-05; checked in the start
   save). 3.0d's trigger adjustment never learnt: its final layer's size is 0.0145 against the aim's 2.08. So nothing would
   reach the row through it. Read directly, rail's layer learns from "crosshair on the point" and "ready" on its first ready
   shot. The part's cost (0.01, pulling every add toward zero on every frame) is not charged on the per-weapon layers: rail
   reloads for 59 frames of 60, pay teaches nothing on those, and the cost would pull its trigger back to lightning's habit.

5. **The aim point of an instant weapon is where the enemy would be now** (owner 12-11, W-128: "with the current measurement
   and knowing the delay he should be HERE"; for every instant weapon, lightning included). What he sees of the enemy is 100 ms
   old. The row carries the seen place forward over that delay by the enemy's speed as he reads it (itself 100 ms old), with
   gravity while the enemy is in the air: the lead code that already exists for instant weapons and was set to 0 in 2.4i. With
   the crosshair on the seen place, a rail passes 32 units behind an enemy strafing at 320 a second, a full body's width. His
   main inputs keep the seen place, so he has both. It is wrong when the enemy changed direction in the last 100 ms: a dodge
   still works against him. The delays' lengths are not changed.
6. **The trigger is told where the crosshair will be after this frame's turn** (W-128). The trigger is rolled after the turn,
   but every "error" and "on the point" fact was worked out before it, and his hand smooths the rolled turn before the shot
   leaves. The trigger reads the error to the aim point less the turn his hand will make this frame (the hand's own code on
   its own state, without its noise), and "on the point after the turn".

**As built (W-126; the list of every column: `SPEC.md`, "The aim and the trigger know the weapon").** The row has 33 columns, 10
fixed and 23 live (`game/weapon_rows.py`, made by `observe()` for all nine weapons of every seat): beside the facts above, "owned",
"in hand", "the enemy's place known" (seen or believed), "inside the reach", and the lead's sixth number, "the floor under the
meeting point" (3.1's `TABLES.md` section 5 names it). The trigger also reads 5 after-turn columns: the error after the turn, coarse
and fine, both axes, and "crosshair on the point after the turn". What the build showed the card had to say more exactly:
- **The projectiles' reach.** The simulator's rocket and plasma ball have no fuse (`P_FUSE` 0: they fly until they meet
  something), so their reach is 8,192 units, the longest line the game traces for a shot; the grenade's is its arc's longest
  throw on level ground, 612.5 units (`P_SPEED[GL]`^2 / 800), and its "inside the reach" is the arc's own "the arc reaches".
- **Point 5's delay.** The seen place is carried over how old it truly is on that frame: his reaction delay with his focus in it
  (`observe()`'s per-seat delay, 3 to 6 frames), not the fixed reaction delay the old lead code read (it now takes the delay as a
  number; his main inputs' AIM5_LEAD stays 0). The enemy's speed is read 100 ms later still (`VEL_DELAY_MS` 100 ms).
- **Point 6's view.** Every shot that leaves on the frame of its command (rail, lightning, the machine guns, the shotgun, the
  gauntlet, rockets, plasma, grenades) leaves with the yaw at the frame's first substep (8 of its 25 ms: 0.32 of the frame's yaw
  turn) and the pitch at the frame's end, from the eye at the first substep (`game_weapons._step_shots`, `game_step._step_move`).
  The trigger's facts are worked out with that yaw and pitch from the game's own hand code without its noise (`game_hand.hand_turn`,
  the step's own function, run on a copy of his hand's state); the eye's own move over 8 ms is not counted. "On the point after the
  turn" is the view inside the box's apparent half width (its square seen from his bearing) and half height around the aim point.
- **The weapon that will be in his hand** is the game's own rule (`game_hand.weapon_after_key`, called by the step): a weapon he
  owns with no ammo can be switched to (his trigger then switches the empty gun on a shot, after the aim). The keys that will play
  and the turn to come do not follow the movement network: his seats never ride it in 3.0e.

**Why both the facts and the per-weapon layer.** Fixed facts alone say no more than "this is rail" would; what they buy is
sharing: rail and rockets are starved of experience, and what he learns with the machine gun or shotgun ("instant, one shot")
carries over by likeness. The per-weapon final layer buys separation: rail's trigger can sit at "off until the crosshair is on
him" without fighting lightning's "hold".

**A play example.** He draws the rail key. On that frame the aim reads "instant, 80 a hit, 1.5 s between shots, error to his
chest 3 degrees, ready in 0.4 s". With lightning the same parts read "6 a hit, 20 a second, reach 768".

**Tests (rule 8; W-126: `tests/e30/test_weapon_rows.py`, `test_part_v2.py`, `test_part_v2_replay.py`).** With all else equal
another played weapon key changes the aim's and the trigger's odds; a key rolled but held leaves them as "none" does; each fixed
fact equals the game's table; each live fact equals the game's own value on scripted frames; the start save plays to the bit as
before the change; the predicted aim point against a strafing, a reversing and a falling enemy; the turn to come equal to the game's
own (its noise off) and "on the point after the turn" against the shot's own line.

**Built once.** 3.1's hands page plans weapon rows with nearly these facts. The game-side code that makes the row is built to
that page and reused by the student; only the reading of it lives in `teacher/`.

## The clock

| Updates | Games without lightning and plasma | Lightning damage dealt pays | Opponents that never take them |
|---|---|---|---|
| 0 to 20 | 50% | 0.25 | none yet |
| 20 to 40 | 50% | 0.25 | update 20's save |
| 40 to 60 | 50% | 0.25 | updates 20's and 40's saves |
| 60 to 80 | fades 50% to none | fades 0.25 to 1 | the same |
| 80 to 120 | none | 1 | the same |

The hold was 40 updates and the run 80 (W-118). The review (F-12): the learning rate warms up over about the first 9 updates and
only half the games lack lightning, which left rail's new trigger 15 to 20 full-strength updates before the fade. Now 60 held,
and 40 in the real game at the end, where the meld's teacher is formed.

Everything in B and C is on from update 0 and stays. Stages open on the clock (rule 18). Checks: 200 games every 20 updates
against 3.0d's end, the real game, each seat under its own saved settings.

**A measurement once the build is in (on hold, the owner's word):** on 3.0d's end, on frames with the enemy in view beyond 768, how often a rail fired on that frame would truly hit under three triggers: crosshair on the seen place, on the predicted place, truly on him. It sizes his view's jitter, which nothing here changes.

**Before the start, on the owner's word:** change 18 built; the "off = identical" replay; the dry run; two updates at full size;
a 200-game check of the start save against 3.0d's end. (Two updates ran clean on the build of changes 1 to 14, W-122; its check
was stopped unfinished. Both run again on the final build.)

## Hand-set or assumed, and what would show each wrong

| Part | Hand-set / assumed | Shown wrong by |
|---|---|---|
| 50% of games without the two weapons | Hand-set (owner) | Too little: under 1 rail shot a minute while owning rail in those games at update 20. Too much: under 40% against 3.0d in the real game at update 20 or 40 |
| 0.25 on lightning damage dealt | Hand-set (owner) | In the real-game half at update 40 the lightning frag share is still over 90% |
| Hold to 60, fade to 80, 120 in all | Hand-set (owner; the split by the design session) | At update 120 the shares are back at 3.0d's: what he learnt did not outlast the fade |
| 40% of league updates against the fixed opponents | Hand-set by the design session | At update 120 against 3.0d's end his weapon shares are 3.0d's: they kept nothing. His lightning share against them shows nothing, as they leave the pad free |
| The pull's floor 0.1 | Hand-set by the design session | He flips between targets: target changes a minute in the checks, and the share of changes that flip back within 2 s in the training record, rise well above 3.0d's at update 20 |
| The rail pad's lift, to the rocket pad's level | Hand-set by the design session | He walks to the rail pad and does not fire it (a fault of C, not of the lift), or the rail pad's share falls back under 3% by update 20 (the lift did not hold) |
| The weapon row's facts and the aim points | Chosen by the design session from the game's tables | With rail in hand he fires with the crosshair off the point (judged at the view the shot leaves with) as often as with lightning; rail and rocket shots fired within one frame of the crosshair crossing onto the point are no more common than in 3.0d (both readouts: `d30e` in the training record and `weapons_by_round` in each check, both sides) |
| The predicted aim point for lightning too | Decided by the owner. With this lead on, 2.4i's lightning hit about 42% against 37% without | Lightning's hit rate in the checks well above 42%, or it reads wrong in his play test |
| The rail is learnable under this hand | Assumed. His sight is 100 ms old, the fire finger holds 100 ms, the view shakes 5.3 degrees a frame. All three hurt a single shot far more than a beam, and none is changed here (measured from people) | He owns rail in games without lightning and still fires under 1 a minute at update 40, with change 18 in |
| The absent pads read as a map without them | Assumed enough, with the "exists" input. **Shown wrong at update 1** (W-137: the target "lightning gun" on 91.6% of his readings in those games). The target is now masked (change 19). His inputs still read the pad as a map without one does: the lightning gun's travel time reads 0, which in a real game is "standing on the pad" (0.6% of real-game frames); the railgun on Lost World reads the same 0 but beside a trained "exists" input, while lightning's "exists" starts at weight 0 | In games without lightning he still walks or holds near where the lightning pad would be, or his value there differs from the same moment with the pad far away |
| New inputs and new layers start at zero | Play at update 0 is still not 3.0d's: the mask, the rocket inputs live off-hand (30 trained columns), the thin-line shots and senses, the floor and the lift change it at once | The 200-game check of the start save, or the first check under 40% |
| The learning rate warms up again | Carried from 3.0d's run file | |

**At the end, a success is:** in the real game against 3.0d's end, rocket frags over 10%, lightning in hand under 40% of the
frames with the enemy in view past 768 while he owns rail or rockets (67% in 3.0d), and no check under 40%. Rail is read
separately: shots a minute while owning it, and its frag share.

## Weaknesses, unasked

- **Rail may still not come.** If change 18 is in and he still does not fire it, what is left is the hand's limits and his
  sight's age; instagib is the next trial.
- **Some return to lightning in the last 40 updates is correct.** Against copies that do not dodge, lightning wins most ranges.
- **Change 18 alters the order of his draws** in the trainer, the checks and the server. It is the largest build risk here.
- **All of it is built in the old stack and stays through 3.1.** 3.0e's end plays live inside `teacher/` beside the student for
  the whole meld; it leaves when `teacher/` does. Only the game-side weapon row is the student's too.
- **"3.0d's own game" no longer exists for the thin-line shots** (one rule for every seat, no switch kept: rule 7). The checks
  play 3.0d's end under its own settings but with the new shots (`DEVIATIONS.md` 9).
- **The 3.1 item tables still hold rows for the lightning and plasma pads** in games without them (`DEVIATIONS.md` 10); nothing in
  3.0e reads them.
- **The grenade launcher and shotgun stay in the games without lightning.** He may lean on them instead of rail.
- **The fixed opponents are his own saves**, not players trained to beat him.
- **Changes 1 and 2 end at their neutral value** and are deleted when the run ends (rule 7).
- **Three older replay tests fail** (`tests/d30`: `test_inputs_slide`, `test_keys_will_play`, `test_start_30d`) because their
  recordings were made with box shots and cannot be remade here; 45 sight tests in `test_inputs_map` expect the box trace.

## Research check

- **The game:** the 768 reach, the 425 ms switch on top of the reload, the rail's 1.5 s and the rocket's 0.8 s are the real
  game's (`docs/research/MECHANICS.md`). Real maps without a weapon exist (Lost World has no rail). The thin line moves the
  simulator toward the real game.
- **Fair (rules 12 to 14):** every input comes from his own senses or inventory; no recording is a target; nothing is dealt and
  no action is held. Change 1 changes the game, not his choice. The lift (17) is one number in the start save, free from then on.
- **Earlier attempts:** 2.2e's rail drills (one weapon dealt, a flag, 10% of rounds: 35 to 40% in the drill, 0 to 1% rail in
  games) and 2.2b's dealt weapons (lost 59-101) trained a flagged side mode inside a game where lightning stayed best. 2.0a and
  2.0c cut damage pay for every weapon alike. 2.2c and 3.0c paid for rail directly: rail in hand 0.3%. None of them changed the
  aim and the trigger, and all ran with the ghost keys, the decays and the pull's spiral in place. That is the assumption they
  shared, and what B and C remove.
- **Other bots:** opponents with a different style in the league against a one-strategy collapse (AlphaStar's league,
  `docs/research/BOTS.md`); these are weaker than trained exploiters, which are 3.3's.

## What the monitoring session reads

Added 12-11 after the start (W-141), from this card's own lines; nothing here is a new aim. The monitoring session reads each line
against the run's numbers and says what it sees; it never judges the run (the skill monitor-run). In this section
every span in backticks is a readout path and nothing else is: a path into the run's update records (one an update, his seats in
training, both kinds of game apart where the path says "real game" or "without lightning and plasma"), or, starting "summary.", a
path into a check (200 games of the real game only, against 3.0d's end; "{he,opponent}" reads his seat | 3.0d's end, so 3.0d's level
is beside his in every check). Fetched with tools/run/readout.py --run 3.0e --path <paths> (and --check-series, --checks, --key).
"Before" is: the start row of --path (3.0d's last training record; it holds no "d30e" path), the stopped start of 12-11
(data/runs/duel_gru_3_0e_stopped_20261211_2015, W-134), or the start save's check, 35-165 (W-129, before change 19; read with
--folder data/runs/duel_gru_3_0e_accept2, check u247). "No number: cannot be read" means no readout holds it: the session says so and
does not guess.

**The aim: the other weapons get play, and it sticks when lightning returns after update 80.**
- Rail and rocket frag share, both kinds of game: `d30e.{real game,without lightning and plasma}.frag_share.{rl,rg,lg}`; in the
  checks `summary.seats.{he,opponent}.weapons_by_round.real game.frag_share.{rl,rg,lg}`. The card: rocket frags over 10% in the
  real game against 3.0d's end at the end (the start check: 13.9% his, 6.0% 3.0d's); rail read apart. What he learnt outlasts the
  fade: at update 120 the shares are not back at 3.0d's (3.0d's: the opponent column). Some return to lightning after 80 is
  correct (weaknesses).
- Time in hand: `d30e.{real game,without lightning and plasma}.in_hand.{rl,rg,lg,mg}`; in the checks
  `summary.seats.{he,opponent}.weapons_by_round.real game.in_hand.{rl,rg,lg}`. Same expectation as the frag shares; the card names
  no level for time in hand except the next line.
- Lightning held far: `d30e.real game.lightning_far_owning_rail_or_rockets`; in the checks
  `summary.seats.{he,opponent}.weapons_by_round.real game.lightning_far_owning_rail_or_rockets`. The card: under 40% at the end
  (67% in 3.0d by the card; the start check: 57.0% his, 74.5% 3.0d's).
- Shots a minute: `d30e.{real game,without lightning and plasma}.shots_a_minute.{rl,rg}` and rail while owning it
  `d30e.{real game,without lightning and plasma}.rail_shots_a_minute_owning_rail`; in the checks
  `summary.seats.{he,opponent}.weapons_by_round.real game.shots_a_minute.{rl,rg}` and
  `summary.seats.{he,opponent}.weapons_by_round.real game.rail_shots_a_minute_owning_rail`. The card: in the games without
  lightning at least 1 rail shot a minute while owning rail at update 20, and still at 40 (two "shown wrong by" lines).
- Hit rates: `d30e.real game.hit_rate.{rl,rg,lg}`, `d30e.without lightning and plasma.hit_rate.{rl,rg}`; in the checks
  `summary.seats.{he,opponent}.hit_rates.{lg,rl,rg}`. The card names a level only for lightning (the predicted aim point, below).
- Hit rates at range: rail only, in training, both kinds of game together: `rail.hit_rate.{near,mid,far}` (bands at
  `rail.band.{0,1}` units). The card names no level. Lightning and rockets at range: no number: cannot be read. The card's
  measurement of rail at range under three triggers is on hold: no number: cannot be read.

**The win rate against 3.0d's end.**
- `summary.win_rate` and `summary.frag_share` at every check. The card: not under 40% at update 20 or 40 (under 40% there would show too
  many games without lightning); the start check's 35-165 was taken by the owner as the cost of the changes (W-129: early checks under 40%
  are flagged but expected); at the end, no check under 40%.

**The clock (A, changes 1 to 3).**
- `d30e.no_lgpg_p` and `d30e.lg_dmg_pay`. The card: 0.5 and 0.25 to update 60, fading to 0 and 1 by 80, then 0 and 1 to 120.
- The two kinds of game: `d30e.{real game,without lightning and plasma}.minutes`. The card: about half each to 60, none without
  lightning from 80.
- The fixed opponents without lightning and plasma, kept at updates 20 and 40: `d30e.vs_fixed_without` (yes on an update whose league
  games were against one), `games.league.opponent_now`, `games.league.{games,won,lost}`. The card: none before update 20; once one
  is kept, the league's opponent in 40% of updates. Their own play (that they keep rail and rockets): no number: cannot be read.

**B: what held the other weapons down.**
- 4, the weapon keys he cannot use are masked: ghost presses are not counted anywhere: no number: cannot be read. His weapon key's
  "keep" share `d30e.weapon_key_no_switch.{real game,without lightning and plasma}` and `switches_per_min` show switching; the card
  names no level for them.
- 5 and 16, no decay on the weapon-key rows and the target rows: no number: cannot be read.
- 8, own splash at 0.9: rockets' share of his time in hand under 300 units `weapon_by_dist.close.rl` (both kinds together; 3.0d's in
  the start row). The card names no level.
- 15, the pull's floor at 0.1: `pull.floor`. Shown wrong if target changes a minute in the checks,
  `summary.seats.{he,opponent}.weapons_by_round.real game.target_changes_a_minute`, or the share of changes that flip back within
  2 s, `plan.changes.back_2s` (3.0d's in the start row), rise well above 3.0d's at update 20. "Well above" names no number: the
  session gives both and says which way they moved.
- 17, the rail pad's target lifted: `d30e.{real game,without lightning and plasma}.target_rail_of_readings`; in the checks
  `summary.seats.{he,opponent}.weapons_by_round.real game.target_rail_of_readings`. Shown wrong if it falls under 3% by update 20.
  The four maps where 3.0d never chose the rail pad:
  `d30e.rail_by_map.{battleforged,campgrounds,furiousheights,toxicity}.real game.target_rail_of_choices`; in the checks
  `summary.seats.{he,opponent}.rail_by_map.{battleforged,campgrounds,furiousheights,toxicity}.real game.target_rail_of_choices`
  (the card: "rail starts as a target he can choose"; it names no level there). Also shown wrong if he walks to the rail pad and
  does not fire it: read with the rail shots a minute above.
- 19, a target that leads nowhere cannot be chosen: `d30e.without lightning and plasma.target_lightning_of_readings` is 0 on every
  update (above 0 is the tools' alarm). What it was for, in the games without lightning: target changes a minute
  `d30e.without lightning and plasma.target_changes_a_minute` (the stopped start: 14.9 falling to 3.7), the machine gun in hand
  `d30e.without lightning and plasma.in_hand.mg` (72% there), the rail and rocket pads as targets
  `d30e.without lightning and plasma.target_of_readings.{RG,RL}`. The card: he goes for rail and rockets in those games.

**C: what each weapon needs.**
- 6, 7, 11 to 14 (rocket inputs and lead off-hand, reach, believed stack, time to fire, "a hit would kill", the view's final turn):
  no number of their own: cannot be read apart from the weapon shares above.
- 9 and 10, the thin-line shots and senses: no number of their own: cannot be read.
- 18, the per-weapon aim and trigger layers: their size, `d30.move_aim_rms.{aim_weapon,fire_weapon}`. The card: they start at zero
  and learn (rail's trigger from its first ready shot); it names no level.
- 18, the trigger off the point: `d30e.real game.trigger_off_the_point.{rl,rg,lg}`,
  `d30e.without lightning and plasma.trigger_off_the_point.{rl,rg,mg}`; in the checks
  `summary.seats.{he,opponent}.weapons_by_round.real game.trigger_off_the_point.{lg,rl,rg}`. Shown wrong if with rail in hand he
  fires off the point as often as with lightning (the tools' alarm compares rg with lg).
- 18, shots on a crossing: `d30e.real game.shots_on_crossing.{rl,rg,lg}`,
  `d30e.without lightning and plasma.shots_on_crossing.{rl,rg,mg}`; in the checks
  `summary.seats.{he,opponent}.weapons_by_round.real game.shots_on_crossing.{lg,rl,rg}`. Shown wrong if rail and rocket shots on a
  crossing are no more common than 3.0d's (the opponent column).
- 18, point 5, the predicted aim point (lightning too): `summary.seats.{he,opponent}.hit_rates.lg` and
  `d30e.real game.hit_rate.lg`. Shown wrong if lightning's hit rate in the checks is well above 42% (2.4i's with this lead). The
  start check: 36.1% his, 43.6% 3.0d's, which has no predicted point. Shown wrong too if it reads wrong in his play test: no number:
  cannot be read.
- 18, the order of draws (the largest build risk): the card names no number. The trainer's own agreement between what played and
  what it learns from, `d30.played_vs_learner_logp.{mean_err,max_err}` (3.0d's in the start row), is where a mismatch would show.

**The rest of the hand-set table.**
- The rail is learnable under this hand: shown wrong if he owns rail in the games without lightning and still fires under 1 a minute
  at update 40 (the rail shots a minute above). The view's shake, which nothing here changes: `d30.turn_sd_view`; in the checks
  `summary.seats.{he,opponent}.view_lg.turn_sd_p50` (5.3 degrees by the card).
- The absent pads read as a map without them: shown wrong if in games without lightning he still walks or holds near where the
  lightning pad would be, or his value there differs: no number: cannot be read.
- New inputs and layers start at zero, play at update 0 is not 3.0d's: shown by the start check (35-165) and the first check under
  40%: `summary.win_rate`.
- The learning rate warms up again: `lr`. The card names no sign.

**Weaknesses the card lists.**
- Rail may still not come: `d30e.{real game,without lightning and plasma}.rail_shots_a_minute_owning_rail`,
  `summary.seats.{he,opponent}.weapons_by_round.real game.frag_share.rg` and the rail lines above. The card's next trial if it does
  not is instagib; the session does not propose it.
- He may lean on the grenade launcher and shotgun in the games without lightning:
  `d30e.without lightning and plasma.in_hand.{sg,gl}`, `d30e.without lightning and plasma.frag_share.{sg,gl}`. The card names no
  level.
- Some return to lightning in the last 40 updates is correct: `d30e.real game.frag_share.lg`, `d30e.real game.in_hand.lg`,
  `summary.seats.{he,opponent}.weapons_by_round.real game.frag_share.lg`, after update 80. The card names no level.
- Changes 1 and 2 end at their neutral values: `d30e.no_lgpg_p` 0 and `d30e.lg_dmg_pay` 1 from update 80.
- The fixed opponents are his own saves, not trained to beat him; the build is in the old stack; 3.0d's own game no longer exists for
  the thin-line shots; the 3.1 item tables keep the absent pads' rows; three older replay tests fail: no number: cannot be read.

## Record

`WORKLOG.csv` W-115 to W-128. Gemini's review of the delays: `GEMINI_REACT_DELAY_REVIEW.md` (untracked); its predicting tracker and its notice that builds and fades are proposed for 3.1's senses, not decided. Gemini's second review: `GEMINI_REVIEW_2.md` (untracked), tested in W-125. Two readouts are built with change 18 because nothing measured them (W-126): per weapon, of the frames a shot leaves with the enemy in view, those fired with the crosshair off the point; of its shots, those fired within one frame of the crosshair crossing onto the point; both judged at the view each shot leaves with. Gemini's first review: `GEMINI_REVIEW.md` beside this file (untracked), tested in W-121.
