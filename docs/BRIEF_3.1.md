# The brief: build the meld (3.1) in this repository

Written 2026-12-05 by the planning session of the first repository, on the owner's word. For a session started in this folder
(`C:\Users\dacla\Documents\gh\qlbot2`), so that this repository's `CLAUDE.md` is its rules.

---

You are picking up a decided piece of work: build, in this repository, the code for run 3.1, the full-model meld. Nothing below is
open for redesign unless you find it wrong, in which case you say so to the owner with your reasons before building anything else.
You design, criticise, decide with the owner and brief; Opus 5.5 workers (`opus-worker`) write code, run tests and measure, each
from a full brief. You answer for every number you pass on.

**How the owner wants to be worked with.** He was badly served in the first repository by cheap and quiet shortcuts. The right
design and never the cheaper, shorter or already-built one. Nothing built that does less than what was asked without telling him
at the time. A part is described to him only from its code path, read for that purpose. Concise answers, the result first, plain
words, no odds. Do what he asks and no more; a question is not a go.

## Read first, in this order

1. `CLAUDE.md`, `STATE.md`, `WORKLOG.csv`, `BACKLOG.md` here, and the memory index. Then `docs/design/STRATEGY_PLAN.md`: the
   long-term plan for strategy, which every part's design page is read against.
2. In the first repository (`C:\Users\dacla\Documents\gh\BobbyBones`, read only): `docs/design/PROPOSAL_2026-12-05.md`. The
   status block at its top holds the owner's decisions and wins over the text below it. Part 2 is this repository, Part 3 the
   student's architecture with the two literature reads, Part 4 the audit (twenty places where the old build did less than its
   name said).
3. There too: `docs/HISTORY.md`, the entries dated 2026-12-05; `docs/design/PRINCIPLES.md` (10 and 11); `docs/runs/3.0/3.0b/CARD.md`
   and `BUILD.md` (the teacher's run); `docs/guides/ARCHITECTURE.md` and `docs/guides/GOTCHAS.md` for the old code.
4. `docs/research/README.md` here, for the game.

## Where things stand

`STATE.md` holds what runs, what is built and the limits while a run is going; it is not restated here. On 12-06 the plan
changed in four places: see "Changed on 12-06" below, which wins over everything else in this brief.

## What was decided (the owner, 12-05)

**The meld.** A fresh network is taught by the whole of 3.0b's stack; it is not the old weights carried on. The student plays its
own games. The frozen teacher runs beside it on the student's frames, with its own memory, and the student is pulled towards the
teacher's final choices (the divergence from the teacher's choice to the student's, on every output) while the normal pays run
from the first update. The pull fades to zero on the clock (about update 100); the teacher's value is taught too; the point where
the pull reaches zero is watched as a stage of its own. Layer normalisation in the student; no matching of hidden features. The
meld is judged only by games against its teacher.

**The student is forward-looking, not a copy.** The owner's words: "the existing network sucks"; the student is built for what
strategy must become (chasing the enemy, holding a place, delaying and denying items), and whatever is known to be wanted later
must be addable without another meld. The teacher teaches the part it knows; the rest is open from the first update, taught by
pay alone. The student is matched to the teacher only among the choices the teacher can make.

**The shape.**

| Part | Size, rate | Job |
|---|---|---|
| Brain | 512 | Knows the game state. Trained only on the simulator's truth; reads rows (the event list) |
| Head | 1024, 5 times a second | Decides the goal and how to play it: picks from a list of candidates held as data (in 3.1: each item the map has, and the enemy's believed position with a real route to it) and sends the hands a learnt signal |
| Hands | 512, 40 times a second | Move, aim and shoot. No separate movement network |
| Critic | its own network, training only | Estimates what is coming from the whole truth (the enemy's real place, stack and weapons, the item timers). It changes no pay; he plays on his own senses |

Also built in from the start: the event list, and a goal list held as data, so that a new kind of goal is a new row and not a new
output. No style input (the owner, 12-05: "this can go"). Later, not now: the brain modelling this opponent (`BACKLOG.md` B-1).

**Decided in the review of this brief (the owner, 12-05 evening; `WORKLOG.csv` W-015). Where the text above differs, this wins.**

- **What 3.1 is.** "3.1 is the meld, the rest comes later. The point of 3.1 is to do the meld AND to make sure the new network CAN
  learn the things that we want to do." It changes the network, not the game: he plays the teacher's game for the teacher's pay.
  It is also a simplification: the start is the 3.0 model, without the earlier months' dead ends.
- **The pay in 3.1 is 3.0b's, unchanged, the win-chance judge included.** The critic's win part trains on real results from the
  first update and pays nothing. In the run after 3.1, in one change: the judge is deleted ("he dies after this"), the win pay
  becomes the game's result carried by the critic's win part, and the item pay becomes the change in the stack difference (the
  enemy's pickups charged to him at the rate his own pay). Nothing ever pays for standing at a place.
- **Who he plays in 3.1:** himself, his own earlier saves of this run, and the frozen teacher. No older networks.
- **The goals in 3.1** are each item the map has and the enemy. No holding places and no bare places: "'go to this place' is not
  a good option for the strategy network to output". After the meld a goal becomes two picks, a what (an item, or the enemy) and a
  where (a zone, or straight to it); a place is never chosen alone. The zones then also become rows the head reads, holding facts
  measured from the map and the moment, never a worth written by hand.
- **What 3.1 must get right because it cannot be added later:** the memory sizes; picking by pointing at rows of data; the hands
  taking the goal as what it is plus a route to a destination (in 3.1 the destination is the what itself); the brain and the
  critic as their own networks; layer normalisation. A test in the build proves the rest is addable: a dummy row kind, a dummy
  input and a second pick are added and his play is identical.
- **The teacher is split in two.** Its head teaches the pick: its choice of "the enemy" maps to the student's enemy row, its
  choices of a holding place are discarded and its other choices rescaled. Its hands are given the student's goal and teach how
  to carry it out. The teacher's value is taught too, fading.
- **Judging:** one record against the teacher, in the one game, each seat under its own settings and hand.
- **In place of the "off = identical" test:** the carried game replays the first repository's game exactly with the teacher
  playing, and the teacher gives the same choices here as there on the same frames.
- **Left for later, on the owner's word:** the length of the fade is discussed when the code is built. He plays 3.0b himself and
  decides whether its end is the teacher. The 2.5 meld "was horribly done" and is no evidence about melding.
- **The first repository is reference only.** "Design according to what is laid out in THIS repo"; anything there from before
  2.1d cannot be fully trusted. What does not make sense is brought to him.

**Changed on 12-06 (the owner; `WORKLOG.csv` W-022, W-026, W-031, W-034). Where anything in this brief differs, this wins.**

- **The teacher is 3.0c's end, not 3.0b's** ("We're starting the repo with 3.0c - that's the baseline and melding it to get the
  first real new model"). The game and the pay 3.1 keeps are 3.0c's (`docs/runs/3.0c/CARD.md`): `aim_1.0`, the 100 ms fire
  finger, the finger inputs, the two sense repairs, rounds 75% whole games and 25% pro starts, the brain on truth only.
- **The head weighs the rows; no target is drawn** (`docs/design/STRATEGY_PLAN.md`, top). Every "pick" and "picking by
  pointing" in this brief reads as shares over the rows; "a second pick" as a second weighing. The hands get the rows' facts
  mixed by the shares, and each row carries its own route. How the teacher teaches this is `docs/design/MELD.md`.
- **The game comes over by `docs/design/CARRY_PLAN.md`**, on branch `carry`. It replaces step 2 of "The order of work" below.
- **The new network's inputs are named and grouped** and it is built right everywhere; the old column order lives only in
  `teacher/` ("we only need to keep the old order for the teacher").

**The game he plays** is 3.0b's, with the old stack's known faults put right here: "the enemy" as a goal leads to the enemy's
believed position; the pros' holding places and every input made from the pros' choices are dropped; each saved network carries
its own per-player settings and plays with them in every seat, the league included; every input has a measured average and spread;
one settings file is the game for training, the checks and the server; nothing switched off is kept; one code path for the
simulator and the server. The hand, the keys and the maps are in `STATE.md`.

## Open, the owner's to decide (bring him a recommendation; do not choose)

- Who he trains against after the meld (the league's variety; exploiters). The pay and the judge were decided on 12-05 (above).
- Any detail of the shape that the proposal leaves unsaid and that is a real fork: for example what the head's signal to the
  hands is, what a row of the candidate list holds, what the critic reads, which of the teacher's inputs the student keeps. An unspecified detail that is not a fork is decided from the design's intent and written in `WORKLOG.csv`.

## The order of work

1. **The design pages** (`docs/design/`: the game, brain, head, hands, critic, the meld, and the principles that have worked),
   each written from the decisions above and from the old code as read, each ending with its forks. **The owner approves a part's
   page before code is written for that part.** In this step you are in a design chat: be critical, recommend, and do not build.
2. **Carry the game over by cuts that are each proven.** Start from the first repository's final simulator as 3.0b plays it and
   take out what this repository does not keep, one cut at a time. Each cut is shown by a fixed-seed replay to leave the game
   identical, or its difference is named and is the intended one. Every name gets a test for what it does (rule 8). A network
   that plays goes through one entry that maps its inputs by name, never a call of its own (the fault of 12-05, `WORKLOG.csv` W-010).
3. **The network, the trainer, the play side** (checks and server on the same code path), `SPEC.md` written by a tool from the
   code and the settings file, then the three tests before a start. The graphics card is free once 3.0b has ended.
4. **3.1's card** for the owner's go: the changes, each hand-set or assumed part and what would show it wrong, the weaknesses
   unasked, the research check, the stages, the length (ask him).

Every step that executes gets its `WORKLOG.csv` row when it starts and its result when it ends; `STATE.md` changes in the same
commit as what changes it. Size tests to minutes and brief only the tests a decision rests on. There is no deadline: the owner
would rather this take months and be right.
