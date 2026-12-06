# The meld (3.1)

**Status: proposed, for the owner's approval. Nothing here is built.** Written 2026-12-05 from the owner's decisions of that day
(`docs/BRIEF_3.1.md`, "Decided in the review"; `WORKLOG.csv` W-015) and from a read of the teacher's code in the first repository
(W-016; the reports with code lines are in `data/reads/`, and the lines a statement below rests on were read by the planning
session). Each section says what is **decided** (his word), what is **proposed** here, and the page ends with the forks that are
his.

**Superseded in part, 2026-12-06 (`WORKLOG.csv` W-022; `STRATEGY_PLAN.md`, top):** the head weighs the rows and no target is
drawn. Sections 3.2, 3.4 and 3.5 (the teacher kept on the student's goal, the goal rows as picks, the kept draw carried over) and
forks 6 and 7 are to be rewritten for that before this page goes to the owner.

## 1. What the meld is (decided)

A fresh network is taught by the whole of 3.0b's stack and plays its own games from the first update. The teacher runs beside it,
never acts on the student's seat, and the student is pulled toward what the teacher would do, on every output. The pull fades to
zero on the clock. The pay is 3.0b's, unchanged, from the first update. The meld is judged by games against its teacher.

3.1 changes the network, not the game. Its two jobs: do the meld, and give the network the shape the later strategy needs.

## 2. The teacher as it really is (read from code)

"The teacher's head" is not one part. Its choice of target, five times a second, is a sum:

| Part | What it adds | Where |
|---|---|---|
| The hands' own 17 target scores | An output of the hands' network, from the hands' memory | trainer `pi`, output 10 |
| The item picker (256) | Its 17 scores, added | `head2.py` `mix_in`, add 1 |
| The slow plan | Twice the log of its forecast of his own target odds 2 s ahead (0 to -9.2) | `head2.py` `pull_vec` |
| The fight lever | One number on "the enemy" only | `fightnet.py` `lever_vec` |

The pick is the largest of (scores + random numbers), and **the random numbers are drawn once and kept for the whole trip**
(trainer 9068-9147). His steadiness on a target comes from those kept numbers, not from the network.

The 17 targets: none, mega, red armor, rocket, rail, lightning, two yellow armors, "the enemy", and eight holding places from the
pros' games. "The enemy" leads to the item or holding place nearest the believed position (`duel_env_ffa.py` 8069-8081).

The hands (512) have a movement branch bolted on (66 inputs of its own, adding to the memory's input and to six outputs). Three of
the 13 outputs are dead (zoom, the legs switch, the way choice).

**The teacher's inputs depend on the teacher's own past.** The simulator builds part of its input row from the network's own brain
answer (cover, rocket splash, the hunt's route, where the legs look) and from the target it is on (the way, its age, the flags).
So the teacher cannot simply be shown the student's frames: for each seat it shadows, the game must keep a second set of these,
made from the teacher's brain and a target.

It has five value outputs, none of which sees the truth, on three different discounts. The exported play file holds none of them;
they are only in the training save.

## 3. How the teacher runs beside the student (proposed)

**3.1 The teacher is a sealed box.** A copy of the first repository's observation code and networks, under `teacher/`, never
edited. It is given the game's state for a seat and a target, and returns the teacher's odds on every output and its values. The
pros' holding places, the inputs made from pros' outcomes, the movement branch's second map table and everything else the
student does not keep live only inside this box and are deleted with it.

**3.2 One teacher beside each student seat, kept on the student's goal.** The teacher's target is set, at every head tick, to the
student's current goal (mapped as in 3.4). Its brain, its memories and its inputs then follow one consistent history: "I am on
this goal, I have seen these frames". From that state it gives two things:

- **for the head:** its odds over targets now ("stay on this, or change to that");
- **for the hands:** its odds on every hand output, carrying out that goal.

This replaces what I first proposed (the teacher's head on its own track, its hands on the student's). The item picker and the
lever read the hands' memory, so two tracks would have needed the whole teacher run twice a frame and would have taught the head
from a history the student is not in. One track is consistent and half the cost. The simulator already has the switch for a
target set from outside (`force_intent`, `duel_env_ffa.py` 10380).

**3.3 What the student is pulled to.** On each output, the divergence from the teacher's odds to the student's:

| Output | Student has it | Pulled |
|---|---|---|
| Forward, strafe, jump or crouch, walk | Yes, same choices | Yes |
| Turn (61 steps), pitch (35 steps) | Yes, same steps (the hand is the same) | Yes |
| Fire, weapon key, lift the mouse | Yes | Yes |
| The goal | A pick from rows (3.4) | Yes, among the rows the teacher can choose |
| Zoom, legs switch, way choice | No (dead in the teacher) | - |
| The head's learnt signal to the hands | Yes | No: the teacher has none; pay alone |

**3.4 Goals: the student's rows and the teacher's targets.**

| Student's row | Teacher's target | Pull on the pick | Pull on the hands |
|---|---|---|---|
| No destination | none | Yes | Yes |
| A pad of mega, red, rocket, rail, lightning, yellow | That kind. Where a map has several pads of a kind the teacher goes to the nearest; its odds go to that pad's row | Yes | Yes |
| The enemy (route to the believed position) | "the enemy" | Yes | Yes, but the teacher's hands walk to the item or holding place nearest the believed position, as they always did. The student's own route input leads to the position itself |
| - | A holding place (8) | Discarded; the rest rescaled | - |
| - | An item the map lacks | Discarded; the rest rescaled | - |

Because the teacher is kept on the student's goal, it is never on a holding place here.

**3.5 The kept draw is carried over.** The student's goal is picked the teacher's way: scores plus random numbers kept until the
trip ends (item taken, goal gone, a respawn). Without it a fresh head would change goal up to five times a second, its hands would
never finish a trip, and every goal would look worthless (the first repository's 1.7a failure). The numbers do not hold him to
anything: when his scores cross, he changes. The slow plan's pull is **not** carried: it feeds a forecast of his own choice back
into that choice, and one head has no need of it.

**3.6 The values.** Each teacher value teaches the critic part with the same pay and the same discount, fading faster than the
pull on the actions. No critic part is made to fit the teacher; which parts exist is the critic's page. The teacher's values come
from its training save.

**3.7 The loss.** The usual pay loss from update 0, plus the pull (its weight on the clock, to zero), plus the critic's losses and
its pull. The brain is trained only on the simulator's truth and is not pulled to the teacher's brain.

**3.8 Who plays.** The student acts on its own seats. Opponents: itself, its own earlier saves of this run, and the frozen teacher
playing a seat of its own (there it plays as itself, with its own kept draw and settings).

## 4. What is read at every check (proposed)

- 200 games every 20 updates against the teacher, each seat under its own settings and hand.
- How often the student's pick equals the teacher's, per output. "Matches but loses" and "does not match" are different faults.
- Goal changes a minute, his and the teacher's.
- The critic's win part: how well it forecasts results, beside the judge's forecast.
- The view's jitter with the lightning gun, as 3.0b's checks have it.

## 5. Tests before the start (decided in outline)

1. The teacher in the box gives the same odds here as in the first repository on the same recorded frames.
2. With the teacher beside him and the pull at zero, a fixed-seed game is identical to one without the teacher (the box changes
   nothing it should not).
3. A dummy row kind, a dummy input and a second pick are added: his play is identical.
4. The start script's dry run; two updates at full size.

## 6. Set by hand or assumed, and what would show it wrong

| Part | Assumed | Shown wrong by |
|---|---|---|
| One teacher track on the student's goal | The teacher's advice is sound in histories it did not choose | Agreement with the teacher high but games against it lost badly while the pull is full |
| The enemy row's hand teaching | "Walk to the nearest item place to him" is close enough to "walk to him" to start from | He picks the enemy row and stops short of him; the row's share falling to nothing after the pull ends |
| Discarding the holding places | The teacher does not live on them | Not known yet: how often 3.0b picks a holding place has not been measured (its check logs have it) |
| The kept draw | Steadiness is needed before the hands can show a goal's worth | Goal changes a minute far above the teacher's |
| The brain starts knowing nothing | It learns from truth within the first updates | The brain's place error at the checks still far above the teacher's when the pull begins to fade |
| The length of the fade | To be discussed when the code is built (owner, 12-05) | The stage after the pull reaches zero |

## 7. Forks for the owner

1. **Pro starts and fight starts.** 3.0b spends 49% of its playing time in rounds that begin from moments of the pros' recorded
   games (their places, stacks, score and clock). Rule 13 says recordings never set where he stands. Recommended: **whole games
   only** in this repository. It is the simplest game and it is what the checks play. What is lost: practice from positions the
   pros got into, which arise in his own games anyway.
2. **The brain's lesson.** 35% of the teacher's brain lesson is on people's recordings. By rules 11 and 13 the student's brain is
   trained on the simulator's truth only. Stated here because it is a difference from "the teacher's game".
3. **Which pads are rows in 3.1.** The teacher can only choose seven kinds of item. Recommended: 3.1's rows are the pads of those
   kinds, the enemy, and "no destination". The other pads (plasma, grenades, shotgun, small health and armor) are new row kinds
   after the meld; the hands still pick up small items on the way, as the teacher's do.
4. **"No destination" as a row.** The teacher has it (he moves as his hands see fit). Recommended: keep it; it is not a place.
5. **The routes include jumps taken from the pros' recordings** (which jumps on a map can be made). Recommended: keep, as a
   measured limit of what a person can jump, not a choice of where to stand. His ruling under rule 13.
6. **The kept draw** (3.5): carried, yes or no.
7. **One teacher track** (3.2) in place of the split agreed earlier: yes or no.
