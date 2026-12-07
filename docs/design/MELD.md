# The meld (3.1)

**Status: proposed, for the owner's approval. Nothing here is built.** First written 2026-12-05; rewritten 2026-12-06 evening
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

3.1 changes the network, not the game. Its two jobs: do the meld, and give the network the shape the later strategy needs.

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

**3.3 What the student is pulled to.** On each output, the divergence from the teacher's odds to the student's:

| Output | Pulled |
|---|---|
| Forward, strafe, jump or crouch, walk | Yes (but see the enemy row, 3.4) |
| Turn (61 steps), pitch (35 steps) | Yes, same steps (the hand is the same) |
| Fire, weapon key, lift the mouse | Yes |
| The head's shares over the rows | Yes, toward the teacher's target odds computed without its random numbers, and only among the rows the teacher can choose: the student's shares on those rows are rescaled to sum to one before the comparison, so the share he gives the other rows is free |
| The head's learnt signal to the hands | No: the teacher has none; pay alone |

**3.4 The student's rows and the teacher's targets.**

| Student's row | Teacher's target | Pull on the shares | Pull on the hands when this row is on top |
|---|---|---|---|
| No destination | none | Yes | Yes |
| A pad of mega, red, rocket, rail, lightning, yellow | That kind; where a map has several pads of a kind, the teacher's odds go to the pad it would walk to (the nearest) | Yes | Yes |
| The enemy (route to the believed position) | "the enemy" | Yes | **Movement keys: no.** The teacher's hands walk to the item nearest him, not to him; that lesson is wrong for this row. Turn, pitch, fire and weapon key: yes while he sees the enemy |
| Every other pad (plasma, grenades, shotgun, small health and armor) | none | No: free from update 0 | No pull; pay alone |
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

**3.7 The values.** The critic's page decides the critic's parts first, from the pay. A teacher value then teaches a critic part
only where their pay and discount are the same; a part with no matching teacher value learns from pay alone. This pull fades
faster than the pull on the actions. The teacher's values come from its training save.

**3.8 The brain.** Trained only on the simulator's truth, never pulled to the teacher's brain. **Proposed:** it is trained on
truth from games the teacher plays before update 0, so the meld starts with a brain that already knows the game. Otherwise the
hands are pulled, in the first updates, to actions that rest on beliefs the student does not yet have.

**3.9 The loss.** The usual pay loss from update 0, plus the pull (its weight on the clock, to zero), plus the critic's losses and
its pull.

**3.10 Who plays (decided).** The student acts on its own seats. Opponents: itself, its own earlier saves of this run, and the
frozen teacher playing a seat of its own.

## 4. What is read at every check (proposed)

- 200 games every 20 updates against the teacher, each seat under its own settings and hand (decided).
- **A second record, against a network he never trains against** (proposed): a save from the middle of 3.0c's run, same game and
  hand, beside the teacher's own record against that save, measured once. The teacher is one of his training opponents, so a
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

## 7. Forks for the owner

1. **The teacher kept on the student's top row** (3.2). Recommended. The other way, the teacher on a target of its own, teaches
   the hands to ignore the head.
2. **The shares pulled to the teacher's odds without its random numbers** (3.3), with the hands given the shares as well as the
   mix (3.5). Recommended. The other way: no pull on the shares at all, the head taught by pay alone from update 0; his early
   games are then far from the teacher's.
3. **The enemy row** (3.4): movement keys not pulled while it is on top; aim and fire pulled while he sees the enemy.
   Recommended. The other way keeps the teacher's walk to the nearest item as a start, as the first version of this page had it.
4. **Every pad a row from update 0** (3.4), the pads the teacher cannot choose free of any pull. Recommended: it is what the brief
   says ("each item the map has"), and it makes the run itself the proof that he can learn a row the teacher never taught. The
   other way: only the seven kinds the teacher knows in 3.1, the rest added after.
5. **"No destination" as a row.** The teacher has it. Recommended: keep; it is not a place.
6. **The brain trained on truth before update 0** (3.8). Recommended.
7. **The second record** against a mid-run save of 3.0c (section 4). Recommended.

Answered since the first version: whole games or pro starts (75 / 25, as 3.0c plays); the brain's lesson (truth only); the pros'
jumps in the routes (kept; their paths and times dropped); the kept draw (gone, W-022).
