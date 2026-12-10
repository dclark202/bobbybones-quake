# The brain (3.1)

**Status: for the owner's approval. Nothing here is built. Reviewed by Gemini 12-09; the changes that follow from it wait
for the owner's word (`docs/runs/3.1/CLAUDE_REVIEW_pages_ref.md`).** The whole network is `STUDENT.md`; what it reads is `TABLES.md`;
the decisions behind this page are `WORKLOG.csv` W-083, W-091, W-092, W-094, W-096, W-100. A line marked **(proposed)** is this
page's own and not yet decided.

## 1. Its job

The brain keeps the picture of the game: where the enemy is and what he has, what stands with every item, what the game's
events so far say about what comes next. **It is taught only by the simulator's truth.** Pay never reaches it and the teacher's
brain never pulls it. It decides nothing. What it knows goes to the head (everything) and to the hands (its summary of the
enemy).

## 2. What it reads

Everything is his senses' (rule 12): no truth enters the brain as an input.

| Input | From | When |
|---|---|---|
| The flat inputs the head and brain are given (about 300, the clock and score among them) | `TABLES.md` section 8 | The mean and the max over the 8 frames since its last tick, so a one-frame sound is not averaged away |
| Item rows (23 to 32 a map), with each pad's spot facts | Section 3, 7a | At its tick |
| The enemy row, with the spot facts of his believed point | Section 4 | At its tick |
| Weapon rows (9) | Section 5 | At its tick |
| Place rows (22 to 64 a map), with their spot facts | Section 7, 7a | At its tick |
| Projectile rows | Section 2 | At its tick (the nearest in the 8 frames) |
| The events (up to 256) | Section 6 | Re-read when a new event arrives |

It ticks 5 times a second (every 8 frames), with the head, from the first frame of a round.

## 3. Its shape

All sizes are values of the one settings file saved with the network (`STUDENT.md` section 4).

1. **Row readers.** For each table one layer that turns a row's columns into 128 numbers, the same weights for every row of the
   table, plus a learnt mark for the table. An empty row is masked, never a row of zeros.
2. **The event reader.** The events in order of time through 2 layers of attention in which an event looks only at itself and
   earlier events. The seconds between two events enter that look through 16 learnt rhythm features of the gap (sines and
   cosines at learnt periods, so "25 seconds after" and "35 seconds after" can each become a direction). An old event's reading
   does not change when a new one arrives, so the work is one look per new event; in learning one pass gives the reading at
   every moment of the rollout. An event still open (a meeting) is re-read when it closes.
3. **The look over everything.** 2 layers of attention over all rows of all tables and the read events together, the flat
   inputs as one more row.
4. **The memory**, 512, fed by a learnt pooling of step 3's rows.
5. **Outputs** (section 4), from the memory and each row's own 128 numbers after step 3.

## 4. What it gives

| Output | To | Size |
|---|---|---|
| The summary of the enemy: his place (forward, left, up from the player), speed, health, armor, weapon, each with how sure | Head, hands | About 16 numbers |
| An answer on each item row | Head | Section 5's lessons for the row |
| An answer on the enemy row | Head | |
| An answer on each place row | Head | |
| The read events (each event's 128 numbers) and the forecast of the next events | Head | |
| Its memory | Head, critic | 512 |

The numbers pass onward; nothing learnt flows back from the head, the hands or the critic into the brain.

## 5. Its lessons (all from truth)

Decided W-096: every lesson of the teacher's brain that still has a meaning, in the per-row form, plus the new ones.

| On | Lesson | Form |
|---|---|---|
| Enemy | His true place now | A spread over the map's standing-point places (the place rows) plus an offset inside the place; scored as likelihood |
| Enemy | His speed; his weapon in hand; the weapons he owns | Likelihood |
| Enemy | His health and his armor, **separately** | A spread over bands of 25 each (decided W-083: not their sum) |
| Enemy | Where he is 1, 2 and 4 seconds on | Per place row: "he passes it within 1, 2, 4 seconds" |
| Enemy | The fight: who dies first within 5 seconds of a contact, and the damage each way over those 5 seconds | One forecast, not split by weapon (decided W-083) |
| Item | The true seconds until it is back | Bands |
| Item | The enemy's true seconds of way to it | Bands |
| Item | Who takes it next, and in how many seconds | Bands for each of the two players |
| Place | The enemy is truly in it now | With the enemy's place above |
| Events | The next event: its kind, in how many seconds, at which place; and the same for the next enemy pickup and the next meeting | Likelihood; the truth is the seat's own list a little later, so it is taught from his own games |

**Gone:** "what the enemy goes for" as the teacher's target number, and the landmark nearest him.

**Scoring by likelihood and bands, not by squared error** **(proposed)**: an answer that says "here or there" is then a usable
answer, and the head can read how sure the brain is.

## 6. In the meld

- **Before update 0** it is trained on games the teacher plays, with the head's and hands' inputs unused. **Ready** (decided
  W-096) when, on fresh teacher-played games, its errors on the lessons the teacher's brain also has (the enemy's place, stack,
  weapon, place) are no worse than the teacher's brain's on the same frames, and the new lessons' errors have stopped falling.
  The table goes to the owner; he opens the run.
- **During the meld** it keeps learning from his own games, at its own learning rate.
- The teacher reads its own brain, not this one.

## 7. Tests (rule 8)

- Truth cannot reach an input: with the enemy's true state changed and his senses held equal, every output is equal to the bit.
- Nothing learnt flows back: the head's and hands' losses leave every brain weight's gradient at zero.
- The event reader looks back only: changing a later event leaves an earlier event's reading equal.
- A masked row changes nothing; the order of rows inside a table changes nothing but which answer sits on which row.
- Each lesson's target is what its name says, on a scripted game (the enemy walks to the mega: "who takes it next" names him,
  with the seconds; and so on, one a lesson).
- The rhythm features: two events 25 s apart and two 35 s apart give different readings with all else equal.

## 8. Set by hand, and what would show each wrong

| Set | Wrong if |
|---|---|
| 5 ticks a second | The enemy's place is worse than the teacher's brain's only in the frames just after he comes into view |
| 128 a row, 2 layers | The errors stop falling while the training error on the same games keeps falling |
| 16 rhythm features | The next-event forecast is no better than "the kind's average gap" |
| Mean and max over 8 frames | A one-frame sound (a pickup heard) is missed more often than by the teacher's brain |
| Bands of 25 for health and armor | The head's choices do not change across a band's edge that matters (100 against 125 armor) |

## 9. Read at every check

Each lesson's error, early (minutes 0 to 3) against late (minutes 7 to 10) in a game; the enemy's place error by seconds since
he was last seen; the next-event forecast against the kind's average; all of them beside the teacher's brain's where it has
the lesson.

## 10. Open on this page

- The exact form of the enemy's place lesson (a place plus an offset, or a grid).
- Whether the brain also reads its own last answers. **(proposed: no; its memory carries them.)**
