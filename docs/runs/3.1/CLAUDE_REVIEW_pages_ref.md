# The design session's answer to Gemini's review of the 3.1 pages

**Written 2026-12-09 (`WORKLOG.csv` W-110).** The review is `GEMINI_REVIEW_pages.md`. Its claims about the code are being tested
by a worker (`GEMINI_REVIEW_pages_check.md`); **every "adopt" below holds only where that check finds the claim true.** Nothing
here is decided: the owner's decisions are listed in section 2, and the pages are changed after his word.

**Overall:** a strong review. Of 14 findings, 13 point at something real. Three are errors of mine in the pages (F-01's "65
targets", F-07's lesson taught from his own list, F-05's horizons taken from notes). Several were already known or decided
after the pages were written (noted per finding).

## 1. Finding by finding

| # | Gemini says | My answer | Needs the owner |
|---|---|---|---|
| F-01 | The teacher has 17 goal outputs, 9 live, not 65. Most item rows have no teacher target: the head's pull either crushes them to zero or leaves them free, and when a free row leads, the hands' pull switches off. No gradient stop from the hands' pull into the head. `log(shares)` breaks on a share of zero and digs a hole the hands cannot climb out of | **Adopt all four.** "65" was my error (65 is the teacher's attention tokens). The pull compares like with like: the student's shares are summed into the teacher's classes, and **every row the teacher has no target for is counted with "no destination"** (the teacher picks such things up on the way with no target set). So the pull is whole, says nothing about which unmatched row, and the teacher beside the seat always has a class to stand on. The hands' pull does not pass into the head (a stop). The hands' look starts from the head's scores with a floor, not from the log of a share | Yes: decision 1 |
| F-02 | "No way", "none on this map" and unknown cells are NaN or 1e9 in live rows; one of them in a network's input ruins it | **Adopt.** One rule at the one place inputs are packed: nothing that is not a finite number enters a network, masked row or not; every cell that can be unknown has a "known" flag beside a finite value. The game-side tables keep NaN as their honest "unknown"; the packing turns it into flag and value, with a test | No |
| F-03 | The item rows mark the exact pad taken when the enemy takes a silent item (ammo, small health, shards) within earshot behind a wall; a sound shared by several kinds still marks the exact pad; no reaction delay on a heard pickup; the event list writes an unseen, unheard 50 health | **Adopt: it is the most serious one, and it is rule 12.** Partly known: the item-rows worker reported it in the form "this is not what was asked", and the old small-item belief has done the same since before 3.0c. Tonight's job (one perception, W-108) makes the item rows follow the event list's rule, which removes part of it. What is left is a decision about the game: which pickups make a sound | Yes: decision 2 |
| F-04 | The event rows hold "seconds ago" and the place turned to his facing, which change every tick, so "an old event's reading never changes" is false and one stored list per rollout feeds early ticks the future. A meeting's row is rewritten at its close, so a stored list shows an open fight's end. The enemy's weapon seen during a meeting is withheld until it closes | **Adopt.** The reader is given only what is fixed about an event (kind, map place, game-clock time, what it held); "how long ago" and "where from me now" enter where the brain's current state looks at the events. A meeting's end becomes **a row of its own** ("the meeting ended": how long, the damage each way, where he was last), so no row is ever rewritten; the weapon seen during a meeting is written when seen. `TABLES.md` 6's "re-run over the whole stored list" is then simply "each event looks back", and the two pages agree | Yes, small: decision 3 |
| F-05 | The critic's page loses the "drops" pay, pulls toward teacher values that do not exist at those horizons, names no lambda, and sums an 87-second advantage into the 40-a-second hands with no cap (the teacher caps it) | **Adopt.** The horizons on my page came from notes, not code. Every pay of the game's book is given to exactly one critic part, with a test that the parts sum to the whole pay. The lambdas and the cap on the long part are the teacher's, stated. **The teacher's pull on the critic is dropped:** there is no teacher value of the same pay and horizon to pull toward, and a critic that sees truth learns the student's values in a few updates while the hands' pull holds his play still | Yes: decision 4 (it changes W-083's fade order) |
| F-06 | Three item columns the hands read are timers in disguise: members believed up, the worth of a group (it counts members believed up), a dropped weapon's time left | **Adopt.** The hands get what a thing would add to him by his own state and what he sees (seen up, seen gone); the believed counts and times go to the head and brain only. `HANDS.md`'s own test then holds | No (it is W-083 applied) |
| F-07 | The next-event lesson taught from his own later list is not truth (rule 11) and teaches deafness; lessons of 15 to 90 seconds do not fit a 9.6-second rollout; the teacher handled it with a buffer that trained only a readout | **Adopt.** My page was wrong and W-091's own words were right ("taught from truth"). The lesson is the true next event of each kind (the enemy's true next big pickup, the true next contact), whether or not he will perceive it. Inside a rollout the far bands are scored as "not before the rollout ends"; the full long labels are used in the pre-training on whole games | No (rule 11) |
| F-08 | The brain's summary of the enemy in "forward, left" held for 8 frames swings with his turn; the teacher keeps it in map coordinates and turns it every frame. Mean and max over 8 raw frames loses negative one-frame spikes; the teacher puts a layer before the pooling | **Adopt both,** as the teacher does it | No |
| F-09 | Of the 54 bodies, the 9 with jump and walk never play (`WALK_NO_JUMP`): 45 are live. Equal-playing choices exist on every frame, and for the weapon key and fire too, not only "when a lock overrides". The aim reads the played weapon, not the rolled key. The teacher's aim add reads the body only; its fire add reads the body and the student's rolled turn and pitch | **Adopt.** 45 bodies. Every rolled choice (body, weapon key, fire) is scored as the sum over the choices that would play the same this frame, by the game's own `keys_will_play`. Aim and fire read what will play. `HANDS.md` and `MELD.md` say the same thing afterwards | Told to him: decision 5 (W-083 said 54) |
| F-10 | A place's "best" hazard is the farthest point from lava (should be the nearest); the test reads the code's own list; the facts' sight rules differ from the game's (distance, height); falls into water count as hazards | **Adopt.** Hazard and "seen from" get the worst case; the test states each fact's own "best" by hand; sight facts use the game's distances; water is fixed with B-16 | No |
| F-11 | Lost without saying so: the floor under the lead point; lead only while seen; the rocket inputs for the brain; whose projectile; four of the teacher's brain lessons (the enemy's direction of movement, time until he next comes into view, the risk of dying off contact, HMG and MG among his weapons) | **Adopt all.** W-096 decided "every lesson of the teacher's brain that still has a meaning": these four have one, and my page dropped them without saying so. The weapon rows keep the floor under the lead point and a "known" flag; the brain reads the rocket inputs; a projectile row says whose it is | No |
| F-12 | Six stale lines across the pages | **Fixed tonight** where the page's meaning is decided (64 events, the zones, the row counts, MELD's open point 4, the head's "last goal") | No |
| F-13 | Dead inputs: two zoom columns, a duplicate column, four trailing columns | **Adopt** (rule 7): the student's flat inputs are declared without them; the teacher's 907 stay inside `teacher/` | No |
| F-14 | The brain's pre-training sees only the teacher's tidy games; a 3.0c save is too weak a yardstick | **Adopt.** A share of the pre-training games is played with noise on the teacher's actions and from recorded starts. The yardstick is a mid-run save of 3.0d (already my recommendation, W-096). The readiness mark is a job the owner looks at and opens, never a hold inside a run (as decided) | Yes, small: decision 6 |

**Gemini's verdicts on the proposed lines:** all taken, with one note. The critic's truth as "the same tables filled with truth"
becomes "tables of the same kinds with the truth's own columns" (no belief ages or seen flags): right, adopted.

## 2. The owner's decisions

1. **The head's pull where the teacher has no target (F-01).** Every row the teacher has no target for is counted with "no
   destination" when the student's shares are compared to the teacher's. Recommended.
2. **Which pickups make a sound (F-03).** In the real game every pickup makes a sound; in the simulator only the mega, the
   armors and the weapons do, and the item rows learnt of silent pickups from the truth. Recommended: every pickup makes its
   real sound, heard by the game's hearing rules with his reaction delay; an item's row changes only from what he sees, what
   he takes, and a sound he hears, and a sound names only what the real sound names (an armor, a weapon, health, ammo), placed
   where he heard it. This changes the game (new sounds); the teacher's inputs keep what they had.
3. **A meeting's end as its own event row (F-04),** so no row is ever rewritten. Recommended. A whole game then needs more rows:
   about 4 a minute more; 256 still holds most games, to be recounted.
4. **No teacher pull on the critic (F-05).** Recommended. The fade order becomes: the head's shares with turn and pitch, then
   the rest of the hands.
5. **45 bodies, not 54 (F-09):** jump with walk never plays. A correction of fact, told.
6. **The brain's pre-training includes messy games (F-14):** a share with noise on the teacher's actions. Recommended: a
   quarter.

## 3. The check of its code claims (W-110, `GEMINI_REVIEW_pages_check.md`)

109 claims about the code tested by a worker: **86 true, 10 partly, 13 false.** Every finding's core claim held; no "adopt"
above is withdrawn. What the check changes:

- **F-01's sizes are about twice too large.** A map has 27 to 36 item rows (not 33 to 54), of which 6 to 8 are of a kind the
  teacher has a target for and 15 to 25 are not. The problem is real at half the size; decision 1 stands. Where a map has two
  pads of a kind, the teacher's target is the one with the shorter way in seconds.
- **F-03's core is true:** a silent pickup within earshot marks its own pad's row, before and after tonight's change, and 3.0d's
  game already does it for the route pads and the stack belief. One part is false: the server does read every item's state
  each frame (`server/seat.py` 533-569), so the leak is the same on the server, not absent there. A 50 health heard without a
  sound is written by the event list by design; decision 2 removes it.
- **F-05:** the cap on the long advantage is on the mean absolute gap between the long and short advantages, not on its RMS;
  `head2.v` learns items and win together at 0.9998.
- **F-09:** a finger is free after 4 frames, and a key token is needed too; the 45 live bodies stand.
- **F-13:** the duplicate is column 512 of column 217; columns 903 to 906 feed the trainer's lesson though no first layer
  reads them.
- **Seen by the checker, not by Gemini:** `HANDS.md` says "no weapon he owns is ever locked", while the weapon key is held 4
  frames after a press: the page means "never masked", and will say so.
