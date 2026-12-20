# The brain (4.0)

**Status: revised 12-10 for W-113 and the review (W-110); for the owner's approval. Nothing here is built.** The review is
`docs/runs/4.0/GEMINI_REVIEW_pages.md`, the design session's answer `CLAUDE_REVIEW_pages_ref.md`, its code claims tested in
`GEMINI_REVIEW_pages_check.md`. The whole network is `STUDENT.md`; what it reads is `TABLES.md`; the decisions behind this page
are `WORKLOG.csv` W-083, W-091, W-092, W-094, W-096, W-100, W-110 (the review's points adopted), W-113 (the owner's six
answers), W-114 (his and the design session's answers on this page's proposed lines; the map as a graph). A line marked **(proposed)** is this page's own and not yet decided.

## 1. Its job

The brain keeps the picture of the game: where the enemy is and what he has, what stands with every item, what the game's
events so far say about what comes next. **It is taught only by the simulator's truth.** Pay never reaches it and the teacher's
brain never pulls it. It decides nothing. What it knows goes to the head (everything) and to the hands (its summary of the
enemy).

## 2. What it reads

Everything is his senses' (rule 12): no truth enters the brain as an input.

| Input | From | When |
|---|---|---|
| The flat inputs the head and brain are given (about 300, the clock and score among them) | `TABLES.md` section 8 | Each of the 8 frames since its last tick through one layer, the same weights for every frame, then the mean and the max of that layer's numbers over the 8 (as the teacher's brain does, `teacher/belief.py:52-54, 77-82`; W-110). So a one-frame sound is not averaged away, and a one-frame value below zero (a hit from his right: "hit came from", sine and cosine, -1 to 1 and 0 on frames with no hit) is not lost, as it would be in a plain max of the raw inputs |
| Item rows (23 to 32 a map, and up to 4 dropped-weapon rows), with each pad's spot facts | Section 3, 7a | At its tick |
| The enemy row, with the spot facts of his believed point; the weapon in the enemy's hand is live on it while he sees him (W-114) | Section 4 | At its tick |
| Weapon rows (9), the rocket's extra inputs among their columns (24: where a rocket along his view would burst and its splash on the enemy, the floor point under the enemy, the wall by him, the lip by an unseen enemy; made on the rocket's row, decided W-114). The teacher's brain reads those (its columns 0 to 683 hold them, `teacher/train/inputs_30d.py:7-9`); the student's brain reads them too (W-110) | Section 5 | At its tick |
| Place rows (22 to 64 a map) and area rows (about 5 to 10, to be built), with their spot facts, what lies in each area, and the pair tables between places and between areas (the seconds of way each direction, the share of one seen from the other, the height difference), read as numbers on each pair when the rows look at each other (decided W-114, `TABLES.md` section 7) | Section 7, 7a | At its tick |
| Projectile rows, each saying whose it is (his or the enemy's; today's 8 slots are 6 the enemy's and 2 his own, `SPEC.md`; W-110) | Section 2 | At its tick (the nearest in the 8 frames) |
| The events (up to 256), their fixed columns only. A heard pickup's row names its item (W-114); the enemy's weapon seen in a meeting has no row (W-114) | Section 6 | Each event read once, when it arrives (W-113) |

It ticks 5 times a second (every 8 frames), with the head, from the first frame of a round. Every number it reads is finite: an
unknown cell reaches it as a "known" flag beside a finite value (`TABLES.md` section 1; W-110).

## 3. Its shape

All sizes are values of the one settings file saved with the network (`STUDENT.md` section 4).

1. **Row readers.** For each table one layer that turns a row's columns into 128 numbers, the same weights for every row of the
   table, plus a learnt mark for the table. An empty row is masked, never a row of zeros.
2. **The event reader.** The events in order of time through 2 layers of attention in which an event looks only at itself and
   earlier events. It reads only what is fixed about an event: its kind, its place on the map, its game-clock time, what it
   held (W-113). The seconds between two events (a difference of two fixed times) enter that look through 16 learnt rhythm
   features of the gap (sines and cosines at learnt periods, so "25 seconds after" and "35 seconds after" can each become a
   direction). No row is ever rewritten (a meeting's end is a row of its own, `TABLES.md` section 6; W-113), so an old event's
   reading never changes: the work is one look per new event, and in learning one pass over the rollout's stored list gives
   the reading at every moment of the rollout (at each moment, only the events he knew by then are looked at).
3. **The look over everything.** 2 layers of attention over all rows of all tables and the read events together, the flat
   inputs as one more row. Here, where its current state looks at the events, each read event is given how long ago it was and
   where its place is from him now (forward, left, up from his feet and facing at this tick) (W-113): what changes with time
   enters at the look, never in the event's own reading. Where two place rows, or two area rows, look at each other, that
   pair's numbers from the pair table enter the look (decided W-114, `TABLES.md` section 7).
4. **The memory**, 512, fed by a learnt pooling of step 3's rows.
5. **Outputs** (section 4), from the memory and each row's own 128 numbers after step 3.

## 4. What it gives

| Output | To | Size |
|---|---|---|
| The summary of the enemy: his place, speed and direction of movement, health, armor, weapon, each with how sure. Place and direction are given in map coordinates at the tick and turned into his facing and feet of every frame until the next tick, so a turn between two ticks turns them with him (as the teacher's brain token does, `teacher/btoken.py:3-7, 143-170`; W-110: held fixed in his facing, a 180-degree turn between ticks would put the enemy on the wrong side) | Head, hands | About 16 numbers |
| An answer on each item row | Head | Section 5's lessons for the row |
| An answer on the enemy row | Head | |
| An answer on each place row and each area row (W-114) | Head | |
| The read events (each event's 128 numbers) and the forecast of the next events | Head | |
| Its memory | Head, critic | 512 |

The numbers pass onward; nothing learnt flows back from the head, the hands or the critic into the brain.

## 5. Its lessons (all from truth)

Decided W-096: every lesson of the teacher's brain that still has a meaning, in the per-row form, plus the new ones. Four of
the teacher's that this page first left out without saying so are restored (W-110, the review's F-11): the enemy's direction of
movement, when he next comes into view, the risk of dying away from a contact, and the heavy machine gun and machine gun among
the weapons he owns.

| On | Lesson | Form |
|---|---|---|
| Enemy | His true place now, at both levels of the map (decided W-114): the area, then the place within it | A spread over the area rows, then over the place rows within the area, plus an offset inside the place; scored as likelihood |
| Enemy | His speed; his weapon in hand; the weapons he owns, every one of the nine (W-110: the teacher's list, `TRACK_OWN`, holds rocket, rail, lightning, plasma, grenade and shotgun only, `game/game_base3_instr.py:213`) | Likelihood |
| Enemy | The way he is moving: the direction of his mean velocity over 0.2 s (the teacher's `dir`, `teacher/track_z.py:9-12`, live at weight 0.25, `settings/train30.toml:114`; W-110) | A spread over directions, weighed by his speed as the teacher weighs it |
| Enemy | His health and his armor, **separately** | A spread over bands of 25 each (decided W-083: not their sum) |
| Enemy | Where he is 1, 2 and 4 seconds on | Per place row: "he passes it within 1, 2, 4 seconds" |
| Enemy | When he next comes into view, while he is not in view: under 1, 1 to 3, 3 to 6, over 6 seconds; and contact within 2 and 5 seconds (the teacher's `appear`, `teacher/ahead.py:10`, and `con2`, `con5`, `teacher/tracker.py:15`; W-110: not the next meeting, which stays open across a 3-second gap, so a peek round a pillar inside a meeting writes no new one) | Bands |
| Enemy | The fight: who dies first within 5 seconds of a contact, and the damage each way over those 5 seconds | One forecast, not split by weapon (decided W-083) |
| Enemy and him | He dies within 5 and within 10 seconds; the enemy dies within 5 and within 10 seconds, **on every frame** (the teacher's `idie5`, `idie10`, `hedie5`, `hedie10`, `teacher/tracker.py:14`; W-110). The fight forecast above counts only the frames within 1 second of damage (`FIGHT_PRE` 1.0, `settings/game.toml:273`; the label rule, `game/game_base3_instr.py:273-276`); this one also covers walking up to a stacked enemy before the first shot | Likelihood |
| Item | The true seconds until it is back | Bands |
| Item | The enemy's true seconds of way to it | Bands |
| Item | Who takes it next, and in how many seconds | Bands for each of the two players |
| Place | The enemy is truly in it now | With the enemy's place above |
| Area | The enemy is truly in it now (W-114) | With the enemy's place above |
| Events | The next event of each kind from the simulator's truth: the enemy's true next big pickup, the true next contact, and the rest of the list's kinds; in how many seconds and at which place, **whether or not he will perceive it** (W-110, the review's F-07; rule 11: taught from his own later list, the brain would be taught that a pickup he did not hear did not happen) | Likelihood |

**A lesson about what comes later** (who takes an item next, the next events, when he next comes into view, the deaths within
5 and 10 seconds, where he is 1, 2 and 4 seconds on) is scored inside a rollout only as far as the rollout reaches (W-110, the
review's F-07; a rollout is 384 frames, 9.6 s, `settings/train30.toml`): where the answer lies past the rollout's end, the bands
past that point are scored together as one, "not before the rollout ends". In the pre-training on whole games (section 6) the
full labels are used. (The teacher's 90-second item race learnt its readout only, from stored states, `teacher/control.py:8-12`.)

**Gone:** "what the enemy goes for" as the teacher's target number, and the landmark nearest him.

**Scoring by likelihood and bands, not by squared error** (decided W-114: "yes spread"): an answer that says "here or there" is then a usable
answer, and the head can read how sure the brain is.

## 6. In the meld

- **Before update 0** it is trained on games the teacher plays, with the head's and hands' inputs unused. **A quarter of those
  games are played with noise on the teacher's actions** (decided W-113, the review's F-14), and pre-training games also start
  from the pros' recorded moments (their share not yet set), so the brain has seen off-route and untidy play before the student makes it at update 0.
  **Ready** (decided W-096) when, on fresh teacher-played games, its errors on the lessons the teacher's brain also has (the
  enemy's place, stack, weapon, place) are no worse than the teacher's brain's on the same frames, and the new lessons' errors
  have stopped falling. The table goes to the owner; he opens the run. It is a job he looks at before the run, never a hold
  inside a run (rule 18; W-110).
- **During the meld** it keeps learning from his own games, at its own learning rate.
- The teacher reads its own brain, not this one.

## 7. Tests (rule 8)

- Truth cannot reach an input: with the enemy's true state changed and his senses held equal, every output is equal to the bit.
- Nothing learnt flows back: the head's and hands' losses leave every brain weight's gradient at zero.
- The event reader looks back only: changing a later event leaves an earlier event's reading equal.
- An event's reading does not change with time: the same list read at two ticks seconds apart, with him moved and turned, gives
  every event the same reading (only the look of step 3 changes) (W-113).
- A masked row changes nothing; the order of rows inside a table changes nothing but which answer sits on which row.
- Each lesson's target is what its name says, on a scripted game (the enemy walks to the mega: "who takes it next" names him,
  with the seconds; and so on, one a lesson). The next-event lesson names an enemy pickup he did not hear (W-110).
- A lesson whose answer lies past the rollout's end is scored as "not before the rollout ends" (W-110).
- The rhythm features: two events 25 s apart and two 35 s apart give different readings with all else equal.
- The flat inputs' frames: a value below zero on one frame of the 8 changes the brain's reading (W-110).
- The summary of the enemy turns with him: with the brain's tick held and him turned 180 degrees, the place the hands read is
  turned 180 degrees (W-110).

## 8. Set by hand, and what would show each wrong

| Set | Wrong if |
|---|---|
| 5 ticks a second | The enemy's place is worse than the teacher's brain's only in the frames just after he comes into view |
| 128 a row, 2 layers | The errors stop falling while the training error on the same games keeps falling |
| 16 rhythm features | The next-event forecast is no better than "the kind's average gap" |
| One layer on each frame, then mean and max over 8 frames | A one-frame sound (a pickup heard) is missed more often than by the teacher's brain |
| A quarter of the pre-training games with noise | The brain's place error at the first check far above its error in pre-training |
| Bands of 25 for health and armor | The head's choices do not change across a band's edge that matters (100 against 125 armor) |

## 9. Read at every check

Each lesson's error, early (minutes 0 to 3) against late (minutes 7 to 10) in a game; the enemy's place error by seconds since
he was last seen; the next-event forecast against the kind's average; all of them beside the teacher's brain's where it has
the lesson.

## 10. Open on this page

- The exact form of the enemy's place lesson (a place plus an offset, or a grid). Its two levels, the area and then the place
  within it, are decided (W-114).

**Closed (W-114):** the brain does not read its own last answers; its memory carries them (decided by the design session).
