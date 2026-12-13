# The design template

What has worked, what has failed, and the form every new part takes. Every new part, input, signal or choice is checked
against this page before it goes on a card (`CLAUDE.md` rule 33). A design that departs from it says so on the card and why.

Each point says what it rests on:

- **Proven**: a run or a measurement showed it.
- **Decided**: the owner decided it; no run has shown it yet. When the run named ends, the point is updated with what it
  showed.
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
- A leftover of the old lock in code or settings (`INTENT_HOLD`) is a fault to delete, not a part of how he plays.

## 2. The standing way to decide

- **Item choice:** decided again five times a second from his beliefs, as 3.0d does. **Proven** (3.0d).
- **Aim, fire, weapon and movement:** one joint choice. The weapon first, then the body keys, then turn and pitch, then
  fire; each part reads the row of the weapon that will be in his hand and the facts it needs (`HANDS.md`). **Decided**
  (W-150 to W-158); 3.0f is its first run.

This is the standing design, not a frozen one. It stays until something beats it in games. A proposal to replace it says
what it beats it on, and with which numbers.

## 3. Facts come as tables

What he knows about weapons and about the map is a table of rows; for every column a value and a "known" flag
(`TABLES.md`). One table serves both players: the enemy's weapon rows read the same fixed facts as his own, never a copy.

- **Weapon knowledge:** his nine rows and the enemy's nine rows. **Decided**; built in 3.0f (W-167); 3.0f is its first run.
- **Map knowledge:** places, routes and what can be seen from where. **Designed** for 3.1 (`WHERE.md`, `TABLES.md`).

## 4. What happened comes as an event list

Things that happened (a pickup heard, a shot seen, a meeting's end) are rows in a list he can read, not counters squeezed
into his memory. **Designed** for 3.1 (`TABLES.md`, `BRAIN.md`).

## 5. Give him the fact directly

A number a choice turns on (a reach, the stack that kills, the time until a weapon can fire) is an input to the part that
makes that choice. His memory is not asked to work out, carry and deliver everything.

- The owner, 12-11 and 12-12: "we need the GRU memory, but asking it to do *everything* in terms of forcing him to use the
  right things is optimistic."
- **Decided**; 3.0e's failure is the evidence against the other way (the weapon in hand was flat across distance: 29, 30 and
  31% rockets in three distance bands). 3.0f is the first run of the direct feeds.

## 6. Every added term is bounded

A new part or signal:

1. starts at exactly zero, so the network plays as before until it learns;
2. learns through its own clipped step, with a cap on how hard it may push against the usual pay on the same output;
3. pays a size cost or a decay (a pull toward where it started, where a pull toward zero would switch a part off);
4. has a readout of its push from the first update, with an alarm line.

- The owner, 12-12: "I think anything needs to have regularization, I want no risk of these factors blowing up".
- Point 1 is **proven** (every part added since 3.0c started at zero and replayed to the bit). Points 2 to 4 are
  **decided**; 3.0e's growing aim layers (no cost on them) are the evidence against the other way. 3.0f is their first run.

## 7. Use the simulator's truth

The simulator made the truth, so it can score choices he did not make. Use that where the rest of the game does not change
with the choice; do not where everything after the choice changes.

- **Where it fits:** which weapon, fire or hold, each aim step, where to look, which keys under fire. The same enemy and the
  same next moments, one thing swapped. **Decided** (W-145); 3.0f is its first run. The owner: "We have to use the fact the
  we create the truth AND can calculate the actual pay even for choices he did not make."
- **Where it does not, yet:** fight or leave. **Proven** not to work by replaying the game both ways (W-162: 903 moments, four
  sets of dice each; the dice moved the outcome more than the choice did, and the cost was 6 to 12 times the rollout's
  play). To be tried again in the meld, with the critic that sees the whole truth judging where each branch ends.
- These scores teach; they are never added to his pay, and they never hold him to an action (rule 14).

## 8. New parts are built in the meld's form

A part added to the teacher is built the way the student will hold it (tables, the order of choices, the side part), so it
carries over without another rebuild. The owner, 12-12: "In general any of these ideas that can be made 'meld like' are the
right designs to make". **Decided**; 3.0f is its first run.

## Keeping this page

- A point moves from decided to proven, or is struck out, when the run it names ends (rule 22's write-up says which).
- A new point needs the owner's word, and says what it rests on.
