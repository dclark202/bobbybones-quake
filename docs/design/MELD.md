# The meld (4.0)

**The teacher is whatever network ends generation 3 (the owner, 2026-12-20, W-256), not 3.0c's end as written below.**

**Status: its seven forks decided by the owner on 2026-12-06 (section 7; `WORKLOG.csv` W-036); two points open (section 8). Nothing here is built. Revised 12-10 for W-113 and the review (W-110); for the owner's
approval** (the review `docs/runs/4.0/GEMINI_REVIEW_pages.md`, the design session's answer `CLAUDE_REVIEW_pages_ref.md`, its code
claims tested in `GEMINI_REVIEW_pages_check.md`; where this page and a block below differ, the latest block wins). First written 2026-12-05; rewritten 2026-12-06 evening
(`WORKLOG.csv` W-035) for what was decided since: the teacher is 3.0c's end (W-026, W-031); the head weighs the rows and no target
is drawn (W-022); the game is 3.0c's, brought here by `CARRY_PLAN.md`; the new network's inputs are named and grouped (W-034).
Each section says what is **decided** (his word) and what is **proposed** here; the page ends with the forks that are his.

Section 2 rests on a read of the teacher's code at 3.0b (W-016; reports with code lines in `data/reads/`). 3.0c's card leaves
those parts as they were, but they have not been re-read at 3.0c's commit. That read is part of the teacher's build (the carry's
stage 5), and anything that differs comes back to this page.

## 1. What the meld is (decided)

A fresh network is taught by the whole of 3.0c's stack and plays its own games from the first update. The teacher runs beside it,
never acts on the student's seat, and the student is pulled toward what the teacher would do, on every output. The pull fades to
zero on the clock. The game and the pay are 3.0c's, unchanged, from the first update. The meld is judged by games against its
teacher.

4.0 changes the network, not the game. Its two jobs: do the meld, and give the network the shape the later strategy needs.

## 2. The teacher as it really is (read from code at 3.0b)

"The teacher's head" is not one part. Its choice of target, five times a second, is a sum:

| Part | What it adds |
|---|---|
| The hands' own 17 target scores | An output of the hands' network, from the hands' memory |
| The item picker (256) | Its 17 scores, added |
| The slow plan | Twice the log of its forecast of his own target odds 2 s ahead |
| The fight lever | One number on "the enemy" only |

The pick is the largest of (scores + random numbers), and the random numbers are drawn once and kept for the whole trip. In 3.0b
that gave 90 trips a player-minute with 91% abandoned (W-022).

The 17 targets: none, mega, red armor, rocket, rail, lightning, two yellow armors, "the enemy", and eight holding places from the
pros' games. "The enemy" leads to the item or holding place nearest the believed position, not to him.

The hands (512) have a movement branch bolted on. The teacher's inputs depend on its own past: part of its input row is built
from its own brain's answer and from the target it is on. So for each seat it shadows, the game keeps a second set of these, made
from the teacher's brain and a target. Its value outputs see only what he senses, and are only in the training save.

## 3. How the teacher runs beside the student (proposed)

**3.1 The teacher is a sealed folder** (`teacher/`, the carry's stage 5): only the code that makes 3.0c's end play, copied and
never tidied, building its own 907 inputs from the game's state. It is given a seat and a target, and returns the teacher's odds
on every output and its values. Everything only it needs (the holding places, the movement branch, the old input order) lives
there and leaves with it.

**3.2 One teacher beside each student seat, kept on the row the student's head weighs most.** At every head tick the teacher's
target is set to the student's top row (mapped as in 3.4). No dice are involved on either side.

Why this and not the teacher on a target of its own: the teacher's hands carry out one target. If that target is the teacher's
own, the hands' lesson is explained by something the student's hands never see, and the cheapest thing for them to learn is to
ignore the head. Kept on the student's top row, the lesson is "carry out what your own head weighs most", for every row the head
can put on top. That is the shape wanted: the head decides, the hands carry it out.

**The teacher is given the student's frame** (decided). The seat's state is what the student's play left: its place, its hand,
its fingers and their timers, the weapon in hand. The teacher's target is the student's top row. Only the teacher's memory and the
inputs made from its own brain's answer are its own.

**3.3 What the student is pulled to.** On each output, the divergence from the teacher's odds to the student's:

| Output | Pulled |
|---|---|
| Forward, strafe, jump or crouch, walk (the student's body, one choice of 45, W-113) | Yes, over what would play (3.11); but see the enemy row, 3.4 |
| Turn (61 steps), pitch (35 steps) | Yes, same steps (the hand is the same) |
| Fire, weapon key | Yes, over what would play (3.11) |
| Lift the mouse | Yes |
| The head's shares over the rows | Yes, toward the teacher's target odds computed without its random numbers (decided W-113, replacing the rescaling first written here): the student's shares are summed into the teacher's classes, every row the teacher has no target for counted with "no destination", and the sums are compared (`HEAD.md` section 5). The hands' pull does not pass into the head |
| The head's learnt signal to the hands | No: the teacher has none; pay alone |

**3.4 The student's rows and the teacher's targets.**

| Student's row | Teacher's target | Pull on the shares | Pull on the hands when this row is on top |
|---|---|---|---|
| No destination | none | Yes | Yes |
| A pad of mega, red, rocket, rail, lightning, yellow | That kind; where a map has several pads of a kind, the student's shares on all of them are summed into it (W-113); the teacher itself walks to the one with the shorter way in seconds (`game/game_targets_route.py:159-162`) | Yes | Yes |
| The enemy (route to the believed position) | "the enemy" | Yes | **Movement keys: no.** The teacher's hands walk to the item nearest him, not to him; that lesson is wrong for this row. Turn, pitch, fire and weapon key: yes while he sees the enemy |
| Every other pad (plasma, grenades, shotgun, heavy machine gun, small health and armor, ammo boxes, dropped weapons) | none | Counted with "no destination" (decided W-113) | No pull; pay alone |
| - | A holding place (8) | Discarded; the rest rescaled (decided) | - |

Every row carries its route in the same form (the seconds to it, the next step toward it). So following a route, taught on the
item rows, is the same skill on the enemy row and on any row added later.

**3.5 What the teacher cannot teach: a split share.** The hands receive the rows' facts mixed by the shares. The teacher carries
out one target, so the meld teaches the hands "carry out the top row" and nothing about what a 60 / 40 split should mean. Two
things follow, both for the head's page:

- The hands should also be given the shares themselves, not only the mix: the mean of two routes that point opposite ways is no
  route, and the hands cannot recover which row was on top from it.
- Pulling the shares toward soft odds pushes toward flat shares, which is the sign W-022 named as its own failure. So the
  shares' spread is read at every check from the first one (section 4).

**3.6 The student has no kept draw** (decided, W-022). The teacher, when it plays a seat of its own as an opponent, plays as
itself, kept draw included.

**3.7 The values.** No teacher value teaches the critic (decided W-113; the owner: "the critic shouldn't learn the teacher"):
no teacher value has the same pay and discount as a critic part (`CRITIC.md` section 5), and a critic that sees truth learns
the student's values from pay alone. The teacher's values are read only beside the critic's, as a mark.

**3.8 The brain.** Trained only on the simulator's truth, never pulled to the teacher's brain. **Proposed:** it is trained on
truth from games the teacher plays before update 0, so the meld starts with a brain that already knows the game. Otherwise the
hands are pulled, in the first updates, to actions that rest on beliefs the student does not yet have. (Decided since: W-036
point 6; a quarter of those games with noise on the teacher's actions, W-113, and games from recorded starts, `BRAIN.md`
section 6.)

**3.9 The loss.** The usual pay loss from update 0, plus the pull (its weight on the clock, to zero), plus the critic's losses
(no pull on the critic, W-113).

**3.10 Who plays (decided).** The student acts on its own seats. Opponents: itself, its own earlier saves of this run, and the
frozen teacher playing a seat of its own.

**3.11 What 3.0c's game means for the pull** (read 12-06 from 3.0c's game on branch `carry`: `game/game_keys.py`,
`game/game_targets.py` 155-183 and 884-1002, `settings/game.toml`; and `docs/runs/3.0c/BUILD.md`).

- **A locked finger has no choice, so it takes no pull.** 3.0c's learner scores each key output by the set of values that would
  have played the same (a locked finger: every value; the weapon in hand drawn again: the same as "none"). The pull uses the
  same sets from the same code: the teacher's odds and the student's are each summed over the values that play alike on the
  student's fingers, then compared. A locked finger gives one set and no pull.
- **Turn and pitch carry no width bonus in 3.0c**, so the teacher's odds there are as sharp as hitting made them. The student's
  learning settings are 3.0c's.
- **STALE, and never to return (owner 12-09, `WORKLOG.csv` W-090: "I don't want to see the 8s lock ever again"): the once-a-second
  reading and the 8-second hold below were read from 3.0c's game code; 3.0d's seats re-decide 5 times a second and the hold never
  decides (W-088). No hold or lock is part of any design here.** The game's own target rule is the teacher's and lives in `teacher/`. Besides the kept random numbers, the game reads a
  target once a second and holds a choice for up to 8 s outside contact (`INTENT_EVERY` 40 frames, `INTENT_HOLD` 8.0,
  `CONTACT_FREE` 1.0). The student has none of it. For a shadowing teacher the target is set from outside each head tick
  (`force_intent`, `game_targets.py` 980-984, which passes the hold). How the once-a-second rule and the trainer's kept draw
  combine has not been read; "five times a second" in section 2 is to be checked in the carry's stage 5.
- **"The enemy" still leads to the item or holding place nearest the believed position** (`_trip_goal`, 159-182). 3.0c did not
  change it. The enemy row's ruling (3.4) stands.
- **The game reads the drawn target outside the target code**: the arrival marks (`game_senses.py` 982-986, 1046-1049), the
  trip's end (`game_step.py` 770-775), the movement branch (`game_legs.py` 219), the scripted players, and **one pay line**
  (`game_pay.py` 325: a mark for pressuring an item the enemy is headed for, by the enemy's target). All but the pay line are
  the teacher's. Whether that pay term pays in 3.0c is not read yet; if it does, "3.0c's pay unchanged" needs a ruling, because
  the student has no target for it to read.
- **The key budget cannot run short.** Each of five fingers acts at most 10 times a second (a 100 ms hold), so at most 50 key
  actions a second against a budget of 64 that refills at 64 a second; the weapon keys take nothing from it (`game_keys.py`
  50-53, 72-82). 3.0c's build test saw it never under 60.6 of 64. It limits nothing, and its input ("the left hand's stamina")
  barely moves. Proposed: the student has neither; both stay only as the teacher needs them and leave with it.

## 4. What is read at every check (proposed)

- 200 games every 20 updates against the teacher, each seat under its own settings and hand (decided).
- **A second record, against a network he never trains against** (decided W-036; 3.0d's run, not 3.0c's, decided W-114: "3.0d
  yes"): a save from the middle of 3.0d's run, same game and hand, beside the teacher's own record against that save, measured
  once. The teacher is one of his training opponents, so a
  record against it alone also measures how well he has learnt that one opponent (3.0a against 2.2e: each won only where it
  trained).
- The shares: the top row's average share, how often the top row changes a minute, and the share by row kind. Flat shares are
  flagged at once.
- Big items picked up a minute, his and the teacher's (W-022's other sign).
- How often his most likely choice equals the teacher's, per output. "Matches but loses" and "does not match" are different
  faults.
- The share and the outcome of the rows the teacher cannot teach: the enemy row's movement, the other pads.
- The critic's win part: how well it forecasts results, beside the judge's forecast.
- The view and weapon readouts of 3.0c's card.

## 5. Tests before the start (decided in outline)

1. The teacher in its folder gives the same odds here as in the first repository on the same recorded frames (the carry's
   stage 5).
2. With the teacher beside him and the pull at zero, a fixed-seed game is identical to one without the teacher.
3. A dummy row kind, a dummy input and a second weighing over the rows are added: his play is identical. This shows the wiring
   only. That he can **learn** a row the teacher never taught is shown by the run itself: the other pads and the enemy row's
   movement (fork 4).
4. The start script's dry run; two updates at full size.

## 6. Set by hand or assumed, and what would show it wrong

| Part | Assumed | Shown wrong by |
|---|---|---|
| The teacher kept on the student's top row | Its advice is sound on targets it did not choose and that change when the student's shares cross | Agreement with the teacher high but games against it lost badly while the pull is full |
| The shares pulled to the teacher's odds without its random numbers | Those odds favour one row clearly enough to teach from | Not measured: how peaked 3.0c's odds are. Flat shares at the first check |
| The enemy row's movement left to pay | Route-following learnt on the item rows carries to it | He puts the enemy row on top and does not close the distance; its share falling to nothing |
| Discarding the holding places | The teacher does not live on them | Not measured: how often 3.0c picks one |
| The brain trained before update 0 | Truth from the teacher's games covers what he meets in his own | The brain's place error at the first check far above the teacher's |
| The mid-run save as second yardstick | It is neither crushed nor crushing | The teacher's own record against it near 200-0 or near 100-100 |
| The length of the fade | Discussed when the code is built (owner, 12-05) | The stage after the pull reaches zero |

**To be measured from 3.0c's end when it exists** (a side job, on the owner's word): how often it picks a holding place; how
peaked its target odds are without the random numbers; how far its hands' odds differ between two targets on the same frames.

## 7. Decided by the owner, 12-06 (`WORKLOG.csv` W-036)

1. **The teacher is kept on the student's top row and is given the student's frame** ("yes obviously, the teacher is given the
   frame based on what the student does").
2. **The shares are pulled to the teacher's odds without its random numbers; the hands are given the shares as well as the mix.**
3. **The enemy row:** movement keys not pulled while it is on top; aim and fire pulled while he sees the enemy.
4. **Every pad is a row from update 0**; the pads the teacher cannot choose take no pull.
5. **"No destination" stays a row.**
6. **The brain is trained on truth from teacher-played games before update 0.**
7. **A second record** against a mid-run save of 3.0c he never trains against. **Changed 12-10 (W-114):** a mid-run save of
   3.0d, not 3.0c ("3.0d yes").
8. **The three measurements on 3.0c's end** (holding places, how peaked its odds are, how far its hands depend on the target):
   a go, once the end exists.

Answered earlier: whole games or pro starts (75 / 25, as 3.0c plays); the brain's lesson (truth only); the pros' jumps in the
routes (kept; their paths and times dropped); the kept draw (gone, W-022).

### Decided 12-07: hearing's "coming or going" (`WORKLOG.csv` W-040, W-042)

In 3.0c's game the input is always 0 (`game/game_senses.py` 183 on branch `carry`: the closing speed is set to zero for every
sound). The owner: it goes into the model. Decided:

1. **What the student is given:** how fast the distance between him and the sound's source changed since the previous sound
   from that same player, with an error of its own, through the same reaction delay as the rest of hearing; and a flag that is
   0 when there is no trend yet (no earlier sound from that player within 1 s; a weapon's hum gives it all the time). Not the
   difference of two heard distances: each carries a fresh 10% error, which at 500 units and 0.3 s between steps is about
   235 units a second of error against a running speed of 320.
2. **The error: 80 units a second, set by hand.** Nothing measured from people exists for it. It would show wrong if he follows
   an unseen enemy through walls better than a person can.
3. **The teacher keeps getting 0**, inside `teacher/` only. Its outputs do not depend on the input, so the pull neither teaches
   nor forbids its use; pay teaches it from update 0, and the brain, trained on truth, can use it from its pre-training on.
4. **Cost, stated:** if the student beats the teacher, the record cannot say how much came from hearing and how much from the
   new shape.

### Changed by 3.0d (12-07; `docs/design/MELD_FROM_3.0D.md`, `docs/runs/3.0d/CARD.md`; `WORKLOG.csv` W-046 to W-052, W-054)

Decided by the owner for 3.0d, and what each replaces on this page. Sections 2 and 3 above are not yet rewritten for it; where
they differ, this block wins.

1. **The teacher is 3.0d's end**, not 3.0c's. Every "3.0c's end" as teacher reads "3.0d's end". It is not built yet; section 2
   is re-read from its code when it exists.
2. **"The enemy" leads to the enemy's believed place** in the teacher too, over the same table of ways the student's enemy row
   reads. Section 3.4's note that the teacher walks to the nearest item is gone.
3. **The teacher's movement network stays exactly as in 3.0c** (owner 12-07, W-057): it adds to his key and turn scores and
   into his memory on every frame with a way; nothing switches or fades it. So the teacher's movement is still the hands'
   scores plus that add, as section 2 has it. New: when the top row is the enemy, the way it adds toward is the way to the
   enemy. The owner's rule (W-056): a hard override of his movement is forbidden; a part beside the network may only add to
   his scores, always present, with a cost on its size, and it goes at the meld.
4. **The pros' holding places are out of the teacher's targets.** Its 9 targets are all rows the student has; the rows the
   teacher cannot choose are the pads only.
5. **The teacher has a movement-and-aim part bolted beside its hands** (W-058), always present, with a cost on its size. It
   adds to the three keys' scores; to the turn and pitch scores, reading the keys that will play this frame; and to the fire
   score, reading those keys and the steps drawn. The three keys stay three separate rolls. The part is not copied: the owner
   (W-058): "This is the simple patch, the meld gets the full design. The meld network *must* be the principled one with the
   right aim+movement+fire cross references." That design is the hands' page (open point 5).
6. **The aim's dice have a memory** (a per-player setting). The pull is on odds and is unchanged; the student's draw uses the
   same function.
7. **Hearing's "coming or going" is live for the teacher too.** Point 3 of the block above ("the teacher keeps getting 0") is
   replaced: teacher and student read the same input. Its point 4 (the cost) goes with it.
8. **Seven new inputs** (the enemy's slide across his view in two parts each way, his sideways and closing speed against the
   line to the enemy, the time until he lands): the student has them by name from its first update.

### Decided 12-09 (`WORKLOG.csv` W-082, W-083; the two reviews in `docs/runs/4.0/`)

1. **The hands weigh the rows themselves.** Each frame the hands look over the rows with their own attention, starting from
   the head's shares. This replaces point 2's "the hands are given the shares as well as the mix" and section 3.5's mix: no
   pre-mixed row is made. The pull on the head's shares is unchanged. Read at every check: how far the hands' weights stand
   from the head's shares (flat shares with the hands doing the choosing is the wrong-if sign).
2. **The weapon inputs are made for every weapon he owns with ammo,** a row a weapon, from update 0: the rocket's burst and
   floor point, the lead point, the grenade's arc. Today they are zero unless that weapon is in his hand
   (`game/game_inputs_belief.py` 16, `game/inputs_groups.py` 193, 264). The teacher keeps reading zeros inside `teacher/`; pay
   alone teaches their use. Cost, stated: the record against the teacher cannot say how much came from them. **Confirmed
   12-10 (W-114):** all 24 of the rocket's extras are columns of the weapon rows, on the rocket's row (`TABLES.md` section 5).
3. **The hand does not wait.** The meld runs under `aim_1.0`; the shake is fixed after it by a retrain on pay (W-043, said
   again 12-09).
4. **On the enemy row, no pull on his movement while the enemy is in view** (W-083). The student always plays its own draw;
   this is only the teaching term. Aim, fire and weapon are still pulled there; movement is pulled while the enemy is out of
   view. Replaces point 3 of section 7 and closes open point 4 of section 8. Why: the teacher's movement network adds 39.5 to
   his scores in contact (3.0d's end comparison, `check.log`; the readout's code not re-read).
5. **Who is given what** (W-083): the hands see each row's place and route, the enemy's believed place and the weapon rows;
   only the head sees the item timers, the race and fight forecasts and the event list. The owner: "this forces the head to
   decide and pass that decision to the hands".
6. **The tables:** items, the enemy (one row), weapons, the last 256 events (W-092), the places drawn from the spot facts, 22 to 64 a map (W-104, W-107). The places are live for the brain in
   4.0; the head's "where" weighing over them opens in 4.1 with the pay change. No masked part is kept.
7. **The brain answers per row:** the teacher's brain lessons, the enemy's seconds to each item, one fight forecast (not split
   by weapon), the enemy's health and armor as separate ranges. The student reads these in place of the "where the brain
   expects the enemy" inputs, whose yaw is converted twice (`tests/names/findings.py` 33).
8. **Head and hands learn from one loss,** the critic's parts summed into the one number. The hands' chain: the weapon key, then
   the body as one choice of 54 (45 since W-113: jump with walk never plays), then aim, then fire (weapon first since W-160: the
   body reads the row of the weapon that will be in his hand, since he moves differently by weapon; decided for 3.0f W-149) (closes open points 3 and 5 of section 8 in outline; the hands' page
   has the form). The head's signal also has a direct path to the hands' outputs. The head reads the rows with attention
   among them. Brain and head tick on a game's first frame. No key budget (closes open point 1).
9. **The fade's order:** the values first, then the head's shares and turn and pitch, then the rest of the hands. Lengths when
   the code is built. **Changed 12-10 (W-113):** there is no pull on the values; the order is the head's shares with turn and
   pitch, then the rest of the hands. The two measurements on 3.0d's end are a go; `BACKLOG.md` B-11 is fixed before 4.0's first check.

### Measured on 3.0d's end, 12-09 (`WORKLOG.csv` W-088; `docs/runs/4.0/measure/teacher_targets.*`)

The two measurements of section 6, by a worker; its numbers, not re-derived here. 10 games, one a map, 61,880 target readings.

- **The target odds without the random numbers are sharply peaked.** The top target's probability: median 0.990, mean 0.895,
  above 0.5 on 95.7% of readings, above 0.95 on 63.0%. With the enemy in view: median 0.958. The target the game holds with
  the random numbers is the top one without them on 89.6% of readings. So the shares have something clear to be pulled to.
- **The hands' odds depend strongly on the target.** On the same frames with the second-ranked target forced (6,460 readings,
  8 frames each; the copies equal to the bit before the forced reading): the mean distance between the two odds (0 the same,
  1 nothing in common) is turn 0.51, pitch 0.39, strafe 0.29, forward or back 0.21, weapon key 0.15, jump 0.03, fire 0.02,
  walk 0.00. The most likely turn step differs on 61% of frames. So "carry out the row on top" is something the teacher's
  hands show.
- **Much of that is the movement network.** With only its add swapped: strafe 0.23, forward or back 0.14, turn 0.31. With only
  the hands' own scores swapped: 0.08, 0.09, 0.39. Following a way is taught to the student largely by the part that leaves.
- **3.0d's seats read their target 5 times a second,** at every item-picker tick; the once-a-second reading and the 8-second
  hold of section 3.11 never decide for them. The teacher beside a seat is set at the same rate as the student's head ticks.

## 8. Open

1. **The key budget** (section 3.11): proposed that the student has neither the budget nor its input.
2. **The pay line that reads the enemy's target** (section 3.11): read 12-07. It pays nothing: `CONTEST_W` and `CEDE_W` are 0
   (`settings/game.toml` 179, 181 on `carry`) and the mark's amount is `min(CONTEST_W x the item's pay, ...)`
   (`game/game_pay.py` 472). Proposed: closed; the term is deleted with the carry's clean-up (rule 7) and the student's pay
   never reads a target.
3. ~~The pull under the joint choice~~ **Closed 12-10 (W-113):** the student's body is one output over the 45 combinations
   that can play (jump with walk never plays: `WALK_NO_JUMP`, `game/game_base2_keys.py:227, 239-246`). The teacher's three key
   outputs and its walk output are multiplied out to 54 and each combination's chance moved to the body that plays it. Every
   rolled choice (body, weapon key, fire) is scored, and pulled, as the sum over the choices that would play the same this
   frame, by the game's own finger code (`game/keys_will_play.py` for the body; the game's locked-finger sets,
   `game/game_keys.py:132-169`, for the weapon key and fire). Aim and fire read what will play. The teacher's aim odds are read
   with the student's played keys, its fire odds with those and the student's drawn turn and pitch (`HANDS.md` sections 4, 5).
4. ~~Movement keys on the enemy row~~ **Closed 12-09 (W-083, decided point 4 above):** no pull on his movement on the enemy
   row while the enemy is in view.
5. **The hands' page**: the form of the joint choice in the new network (the owner continues that discussion here).
6. **The gauntlet** (owner 12-07: "if what's keeping him from using it is an ammo issue it should be fixed"). Read on `carry`:
   the game does not hold him back by ammo. The weapon key needs only that he owns the weapon (`game/game_hand.py` 346-347; he
   always owns it, `game_setup.py` 152), and the trigger lets the gauntlet fire at 0 ammo (`game/game_weapons.py` 614). The
   ammo input is the constant 0, and a constant input to the teacher's flat first layer is the same as no input, so it cannot
   be what he reads. What the code does show: a reach of 52 units at 50 damage per 0.4 s (`game_base1.py` 90-93); he spawns
   with a loaded machine gun; an empty gun switches to the gauntlet last (`AUTO_ORDER`, `game_base1.py` 941); the weapon
   lesson never names it (`game/game_targets.py` 968-975; whether that lesson teaches in 3.0c is not read). Whether he ever
   holds it is not measured. Proposed: where the new network reads the weapons through shared weights, the gauntlet's ammo
   reads as full and never falls; where it does not, the input goes (rule 7).
   **Decided 12-07** (W-042): that, and no measurement ("I do not care about the gauntlet, I just want him to not be
   systematically locked out of it"). The rule for the new network: nothing in it or its training locks him out of a weapon he
   owns: no mask, no lesson that leaves a weapon out, no input that reads as empty. The pull toward the teacher's weapon odds
   fades to zero and is not a lock. A test holds it: with only the gauntlet usable, his weapon key takes it and it fires.
