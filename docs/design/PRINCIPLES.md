# The design template

What has worked, what has failed, and the form every new part takes. Every new part, input, signal or choice is checked
against this page before it goes on a card. A design that departs from it says so on the card and why. What each idea did in which run:
`docs/HISTORY.md`.

Each point says what it rests on:

- **Proven**: a run or a measurement showed it.
- **In use**: in the network since the run named; no run has shown by itself what it is worth.
- **Decided**: the owner decided it; no run has shown it yet.
- **Designed**: on a design page, not built.

Written 2026-12-12 (WORKLOG W-169), on the owner's word: "Let's add it to the rules that no design like that 8s lock should
be used, and that the method that we've settled on for item decisions and aim choice is the best one used yet."

## 1. No timed hold on any choice of his

No lock, minimum dwell or once-a-second reading on any choice, in any page, brief or code. He decides again continuously; a
choice lasts because it keeps paying, not because a clock holds it.

- **Proven.** Every timed hold on his target failed or was hated (`STRATEGY_PLAN.md`'s list). 3.0d's seats decide again five
  times a second (W-088) and 3.0d is the best network.
- The owner, 12-09: "This has been gone FOREVER and should never be put back into place. The decision making engine of 3.0d
  is the correct one, I don't want to see the 8s lock ever again". 12-12: "There is no 8 second hold. It's been out for a
  long while".
- The old lock and its settings were deleted from the code in 3.0f. Comments and old records that name `INTENT_HOLD` describe the past.

## 2. The standing way to decide

- **Item choice:** decided again five times a second from his beliefs, as 3.0d does. **Proven** (3.0d).
- **Aim, fire, weapon and movement:** one joint choice. The weapon first, then the body keys, then turn and pitch, then
  fire; each part reads the row of the weapon that will be in his hand and the facts it needs (`HANDS.md`). **In use** since 3.0f.

This is the standing design, not a frozen one. It stays until something beats it in games. A proposal to replace it says
what it beats it on, and with which numbers.

## 3. Facts come as tables

What he knows about weapons and about the map is a table of rows; for every column a value and a "known" flag
(`TABLES.md`). One table serves both players: the enemy's weapon rows read the same fixed facts as his own, never a copy.

- **Weapon knowledge:** his nine rows and the enemy's nine rows. **In use** since 3.0f (W-167). Not enough by itself: 3.0g had
  it and stayed on the lightning gun.
- **Map knowledge:** places, routes and what can be seen from where. **Designed** for 4.0 (`WHERE.md`, `TABLES.md`).

## 4. What happened comes as an event list

Things that happened (a pickup heard, a shot seen, a meeting's end) are rows in a list he can read, not counters squeezed
into his memory. **Designed** for 4.0 (`TABLES.md`, `BRAIN.md`).

## 5. Give him the fact directly

A number a choice turns on (a reach, the stack that kills, the time until a weapon can fire) is an input to the part that
makes that choice. His memory is not asked to work out, carry and deliver everything.

- The owner, 12-11 and 12-12: "we need the GRU memory, but asking it to do *everything* in terms of forcing him to use the
  right things is optimistic."
- 3.0e's failure is the evidence against the other way: the facts went through his memory, and the weapon in hand was flat across
  distance (29, 30 and 31% rockets in three distance bands). **In use** since 3.0f, fed to the part that chooses.

## 6. Every added term is bounded

A new part or signal:

1. starts at exactly zero, so the network plays as before until it learns;
2. learns through its own clipped step, with a cap on how hard it may push against the usual pay on the same output;
3. has its **output** bounded. A pull on its weights does not hold the output: the chooser's last layer reached 22.5 against a mark of 5
   in 3.0g, and in ex_3.0_2 the weights held while the output grew to 5.94. **Proven.** ex_3.0_3 bounded the output at 1.5 with
   a cost of 0.01, and the part stayed near zero (0.12 at the most) and unread: a bound with a cost can also silence a part;
4. has a readout of its push from the first update, with an alarm line.

- The owner, 12-12: "I think anything needs to have regularization, I want no risk of these factors blowing up".
- Point 1 is **proven** (every part added since 3.0c started at zero and replayed to the bit). A wrong input is corrected even when that
  changes the start (owner, 12-19).
- A limit that stops a lesson must not stop the pull that holds it as well: in 3.0g, which collapsed, both stopped together (W-208).

## 7. Use the simulator's truth

The simulator made the truth, so it can show him what a choice he did not make would have been worth.

- **Only where nothing can react inside the replay's time:** each aim step of an instant weapon (the shot leaves 50 ms after the step; the
  enemy sees him 100 ms late). **Proven** in 3.0f's pilot (lightning's hit rate 43.5% to 57.5%). The owner: "that's the only appropriate use". (said 12-13, before the rocket lessons)
- **A shot, flown by the game's own rule:** whether to fire a click weapon now or wait, and where to aim a rocket. **In use** in ex_3.0_2
  (the rail, the shotgun) and ex_3.0_3 (rockets). For rockets at an enemy in view it held: the judged rocket dealt what the real one did (0.846 against 0.849), and
  damage a rocket rose from 24 to 35. At a hidden enemy it did not (13 to 9, with three times the rockets).
- **Not by replay with one thing swapped** in a fight. **Proven** wrong in 3.0f (13-187): the recorded enemy never reacts to the swapped choice
  (W-183, W-184).
- **Not by copies of the game played on.** Dropped after 3.0g (19-181): a copy shows how well he plays a weapon today, so the weapon he
  already played won every time. The owner: too noisy to learn from.
- **One moment's answer is not a label.** Over 903 moments the dice moved the outcome more than the choice did (W-162).
- Look for more of these in every design: the owner, 12-12, "This kind of learning is exactly what I keep sort of forgetting we can do. let's
  try to exploit it more".
- Nothing here holds him to an action.

## 8. New parts are built in the meld's form

A part added to the teacher is built the way the student will hold it (tables, the order of choices, the side part), so it
carries over without another rebuild. The owner, 12-12: "In general any of these ideas that can be made 'meld like' are the
right designs to make". **In use** since 3.0f.

## 9. The player

Standing decisions of the owner about what he is.

- **He fights.** Items matter only as they win fights. Nothing steers him to an item or takes a fight from him. No part **replaces** his movement;
  a part beside the network may **add** to his scores (always present, with a cost on its size, gone at the meld).
- **Movement and aim are one choice:** people aim by strafing, often mirroring the enemy. Keys (jump and crouch too), turn, pitch and fire are
  decided together, reading each other. A measurement sizes it; it does not decide whether.
- **Three roles.** The brain knows the state of the game and learns only from the simulator's truth. The head decides where to go and how to play
  it. The hands move, aim and shoot. Head and hands learn together from pay.
- **What he believes of the enemy is the brain's:** place, health, weapons and ammunition. The mega and the armors are picked up, never "owned".
- **With no enemy in view he watches where the enemy will appear.** Only strafe jumping pulls the view.
- **The hand and the eyes are part of the game.** `aim_1.0` is the one in use, not settled for good: it is changed when a goal needs it (3.1's
  "reasonable limits on aim"). A change retrains him; it never blocks the meld.
- **The meld.** Parts added beside the network to learn a job are folded into one fresh network, taught by the whole stack while it plays its own
  games, the pull to match fading to zero on the clock. The student is built for what he must become, not as a copy: nothing known to be wanted
  later may need another meld. An old shape survives only inside `teacher/`. The teacher is whatever network ends generation 3 (owner, 12-20).
- **Recordings of people** measure human limits and may start a round. Never a target, a pay, a lesson, or where he stands.

## Keeping this page

- When a run ends, `review-run` moves the points it touched: to proven, or struck out.
- A new point needs the owner's word, and says what it rests on.
