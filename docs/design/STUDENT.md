# The student: the new network's shape (3.1)

**Status: revised 12-10 for W-113 and the review (W-110); for the owner's approval.** Reviewed 12-09 by Gemini
(`docs/runs/3.1/GEMINI_REVIEW_pages.md`); the design session's answer is `docs/runs/3.1/CLAUDE_REVIEW_pages_ref.md`, its code
claims tested in `GEMINI_REVIEW_pages_check.md`; the owner answered its six decisions 12-10 (`WORKLOG.csv` W-113), and the pages' proposed lines and open choices 12-10
(W-114).

**Status: an overview of what the owner decided on 2026-12-09** (`WORKLOG.csv` W-082, W-083, W-085, W-091, W-092, W-094, W-096),
written so the brain's, head's, hands' and critic's pages can be written against one place. **Nothing here is built.** Where a
line is a recommendation not yet decided, it says so. What he reads is `TABLES.md`; how the teacher teaches him is `MELD.md`;
what comes after is `STRATEGY_PLAN.md`. The two reviews this came out of are in `docs/runs/3.1/`.

## 1. The flow

The owner, 12-09: "the flow is raw info -> brain -> head -> hands but there's also connection brain -> hands and raw info to
head and hands".

```
                         THE GAME (his senses only)
   flat ~300 | items | enemy | weapons | places | projectiles | events
        |________________________|_________________________|
                                 |
  +------------------------------v-------------------------------------+
  | BRAIN   memory 512, 5 times a second                               |
  | taught only by the simulator's truth; pay never reaches it         |
  |  event reader: the events in order, each looking back at the       |
  |    earlier ones, the seconds between them part of the look;        |
  |    fixed columns only, each event read once                        |
  |  row readers: items, enemy, places, weapons, projectiles           |
  |  flat inputs: each of the 8 frames since its last tick through     |
  |    one layer, then mean and max                                    |
  |        -> attention over all rows -> memory 512                    |
  |  gives:  a summary of the enemy (place, stack, weapon)             |
  |          an answer on each item, enemy and place row               |
  |          the read events                                           |
  |          a forecast of the next events                             |
  +------------------------------+-------------------------------------+
                                 | numbers only, nothing learnt flows back
  +------------------------------v-------------------------------------+
  | HEAD   memory 1024, 5 times a second                               |
  |  reads: every row with the brain's answers on it, rows looking     |
  |         at each other; the read events; timers; clock and score;   |
  |         its own last shares                                        |
  |  gives: scores and shares over [no destination, each item, the     |
  |         enemy] by weight, no dice  +  a signal (64 numbers)        |
  +------------------------------+-------------------------------------+
                                 | scores, shares and signal
  +------------------------------v-------------------------------------+
  | HANDS   memory 512, 40 times a second                              |
  |  reads: the fast flat inputs; each row's place and route, weighed  |
  |         by its own look starting from the head's scores (with a    |
  |         floor); the brain's summary of the enemy; weapon rows;     |
  |         projectiles;                                               |
  |         the signal (into its memory and straight to its outputs)   |
  |  rolls, in one chain:                                              |
  |    body (45)  ->  weapon key (10), mouse lift (2)                  |
  |               ->  turn (61), pitch (35)  ->  fire (2)              |
  +------------------------------+-------------------------------------+
                                 | keys, aim, fire
                                 v
                              THE GAME

  CRITIC  (training only, its own network)
    reads the truth of both players and the student's own memories
    gives a value for each kind of pay, and the game's result
```

## 2. What is decided, part by part

| Part | Decided |
|---|---|
| **Brain** | 512, 5 times a second, taught only by truth, never pulled to the teacher's brain. Reads every table; the map as a graph at three levels, standing points, places and areas, with a table of pairs between places and between areas (W-114, `TABLES.md` section 7), and says where the enemy is at both levels, the area and then the place within it. Reads the events as a sequence (W-091), their fixed columns only; how long ago and where from him now enter where its state looks at them (W-113). Answers per row (W-083). Carries every lesson of the teacher's brain that still has a meaning, in the per-row form (with the four first left out: the enemy's direction of movement, when he next comes into view, the deaths within 5 and 10 seconds on every frame, every weapon he owns, W-110), plus the enemy's seconds to each item, one fight forecast (not split by weapon), the enemy's health and armor as separate ranges, and the next events, from truth whether or not he perceives them (W-096, W-091, W-110). "What the enemy goes for" as a target number is dropped. Its summary of the enemy goes straight to the hands too (W-092), in map coordinates turned to his facing every frame (W-110). Trained on teacher-played games before update 0, a quarter of them with noise on the teacher's actions (W-113) |
| **Head** | 1024, 5 times a second. Shares over "no destination", each item row, the enemy row, by weight, no dice (W-022). A learnt signal. Reads the rows with attention among them and with the brain's answers on them. It alone, with the brain, sees the timers, the forecasts and the events (W-083). It does not read the hands' memory (W-096). The place rows are context in 3.1; its "where" weighing over them opens in 3.2 (W-083), over places, never an area first (W-114); the area rows and the pair tables are read as context (W-114). Reads the weapon rows as rows (W-114) |
| **Hands** | 512, 40 times a second, nothing bolted beside them. They weigh the rows themselves each frame, starting from the head's scores with a floor (W-113), with no set limit on their own look (W-082, W-096). They see a row's place and route, the enemy's believed place and the weapon rows, and no item column that counts or times a belief (W-110). The signal enters their memory and their outputs directly (W-083). One chain a frame: the body as one choice of 45 (W-113), then the weapon key and the mouse lift reading the body that will play, then turn and pitch reading the body and weapon key that will play, then fire reading all of them. Every rolled choice (body, weapon key, fire) is scored as the sum over the choices that would play the same this frame, by the game's own finger code (W-113) |
| **Critic** | Its own network, training only. Reads the truth of both players and the student's own memories (W-096). A part for each kind of pay: items and stack, fight, the judge (3.1 only), and the game's result, which pays nothing in 3.1 |
| **Learning** | Head and hands learn from one loss: the critic's parts are summed into one number a frame, and the head learns through the hands (W-083). The hands' pull toward the teacher does not pass into the head (W-113). The brain and the critic have lessons of their own |
| **Never** | A die in the head (W-022). A hold, lock or minimum stay on any choice (W-090). A part beside the network that pushes his keys (W-056). A mask on a weapon he owns (W-042). A number that is not finite in any network's input: an unknown cell is a "known" flag beside a finite value (W-110) |

## 3. Movement, aim and fire as one choice

The owner, 12-07: "The meld network *must* be the principled one with the right aim+movement+fire cross references" (W-058).
Three things together give it.

1. **One memory decides all of it.** No movement network, no added part.
2. **The inputs that tie body to aim** from the first update: the enemy's slide across his view, split into the enemy's part
   and his own; his sideways and closing speed against the line to the enemy; the time until he lands; each finger's state.
3. **The chain within a frame.** The body is chosen first, as a combination. The aim reads the body that will actually play
   after the finger locks, so it corrects for his own strafe in the same frame. Fire reads the body, the weapon and the turn and
   pitch just rolled, so he fires on the frame the rolled aim is on and holds when it is not. The order is one-way on purpose: a
   key holds at least 100 ms, the aim changes every 25 ms, so the slow thing is chosen first. A frame's action is scored as the
   product of the chain's steps: pay credits them together.

**Shown by:** tests that, all else equal, another played body changes the aim's odds and another rolled turn changes the fire
odds. **Read at every check:** the share of fight time he moves sideways with the enemy; his whole slide against the enemy's
part (3.0d: 1.36; under 1 means he is cancelling it); the lightning's hit rate standing against in the air.

## 4. The sizes (decided W-096; each a value of one settings file, saved with the network)

"Make sure these can be changed if needed (i.e., if we need to re do the meld)." No size is written into the code.

| | Size |
|---|---|
| Memories | Brain 512, head 1024, hands 512 |
| A row's width in every reader | 128 |
| Event reader | 2 layers, each event looking back only; the gap between events through 16 learnt rhythm features |
| Brain | 2 attention layers over all rows and the read events, then the memory |
| Head | 2 attention layers among the rows, a look over the read events, then the memory; the signal 64 |
| Hands | The flat inputs through two layers of 256; one look over the item, enemy, weapon and projectile rows; then the memory |
| Outputs | Body 45 (W-113), weapon key 10, mouse lift 2, turn 61, pitch 35, fire 2 |
| Critic | A slow memory 512 at 5 a second and a light part every frame; four parts at the teacher's horizons (about 87 s for items and stack, about 17 s for the fight) |

## 5. What teaches each part in the meld

| Part | Taught by | In the meld |
|---|---|---|
| Brain, with the event reader | Truth only | Trained on teacher-played games before update 0 (a quarter with noise on the teacher's actions, W-113; and games from recorded starts), then on his own games. **Ready** (W-096) when its errors on fresh teacher-played games are no worse than the teacher's brain's on the same frames, and the new lessons' errors have stopped falling; the table is brought to the owner and he opens the run |
| Head | Pay, through the hands | Its shares, summed into the teacher's classes (every row the teacher has no target for counted with "no destination"), pulled toward the teacher's target odds, fading first with turn and pitch (W-113). Its signal has no teacher |
| Hands | Pay | Each output pulled toward the teacher's, fading last. On the enemy row no pull on his movement while the enemy is in view (W-083) |
| Critic | The pay that followed | No teacher pull (W-113: "the critic shouldn't learn the teacher"). Every pay in exactly one part (W-110) |

The teacher has no event list, no per-row answers and no next-event lesson: the pull teaches none of them. Measured on the
teacher (W-088): its target odds are sharply peaked (median top probability 0.990) and its hands' odds depend strongly on the
target (turn 0.51 apart on the same frames), so there is something clear to teach from.

## 6. Open

- The run's mechanics (the fades' lengths, the pull's size, the opponents' shares): reviewed with the owner once the code is
  built (W-096). Recommendations are in `WORKLOG.csv` W-096's chat and not decided. The second yardstick is decided: a mid-run
  save of 3.0d (W-114).
- The input columns of `TABLES.md`: walked through and decided 12-09 (W-100): ammo boxes and every weapon pad get rows and a
  belief, 4 dropped weapons, the places redrawn from the spot facts, the pros' places gone. Decided 12-10 (W-114): the item
  rows and their columns as written, a group's worth for the hands by the members he sees; a heard pickup names its item;
  the enemy's weapon a live input with no event row; the rocket's extras columns of the weapon rows; the map as a graph.
- To be built before the network reads them: the areas and the pair tables, with the areas drawn on the ten maps for the
  owner's look (`BACKLOG.md` B-25); every pickup's real sound, which pickups sound alike read from the game's sound files
  (B-22); the event list's changes and its count of rows a game (B-23, B-24).
- The hands read the map's graph as the row of the place he stands in and its neighbours' (decided W-114).
- Still open on the pages: the form of the enemy's place lesson (`BRAIN.md` section 10); the floor's size and the pull on a
  kind a map lacks (`HEAD.md` section 10); the aim points' cost (`HANDS.md` section 9).
- Later: maps with doors (B-26).
- The code lives in `network/` and `train/` (decided W-100).
- The four pages (`BRAIN.md`, `HEAD.md`, `HANDS.md`, `CRITIC.md`): written 12-09 (W-106), revised 12-10 for W-113 and the
  review (W-110), and for W-114; for the owner's approval.
