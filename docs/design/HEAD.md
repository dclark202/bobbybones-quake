# The head (3.1)

**Status: revised 12-10 for W-113 and the review (W-110); for the owner's approval. Nothing here is built.** The review is
`docs/runs/3.1/GEMINI_REVIEW_pages.md`, the design session's answer `CLAUDE_REVIEW_pages_ref.md`, its code claims tested in
`GEMINI_REVIEW_pages_check.md`. The whole network is `STUDENT.md`; what it reads is `TABLES.md`; the decisions behind this page
are `WORKLOG.csv` W-022, W-082, W-083, W-090, W-096, W-110 (the review's points adopted), W-113 (the owner's six answers), W-114
(his and the design session's answers on this page's proposed lines; the map as a graph). A
line marked **(proposed)** is this page's own and not yet decided.

## 1. Its job

The head decides what he is about: how much of his attention each thing on the map gets, and what to tell the hands about how
to play it. It names no intent and draws no target. It re-decides 5 times a second from scratch: **nothing holds a choice**
(the owner, W-090: the hold "has been gone FOREVER and should never be put back").

## 2. What it reads

| Input | From |
|---|---|
| Every item row, the enemy row (the weapon in the enemy's hand live on it while he sees him, W-114), every place row and area row with the pair tables between them (W-114), the weapon rows read as rows (decided W-114; nothing weighs them), with the brain's answer on each | `TABLES.md`; `BRAIN.md` section 4 |
| The brain's summary of the enemy, its memory, the read events and the forecast of the next events | `BRAIN.md` section 4 |
| The flat inputs for the head: his own stack (his weapons and ammo are the weapon rows, W-114), the clock, the score, the game left, the timers | `TABLES.md` section 8 |
| Its own last shares and last signal | Itself |

It alone, with the brain, sees the timers, the forecasts and the events (decided W-083), and the item rows' believed counts and
times: the members of a group he believes up, what an item is worth by that belief, a dropped weapon's time left (W-110, the
review's F-06; `TABLES.md` section 3). It does not read the hands' memory (decided W-096).

## 3. Its shape

1. Each row's columns and the brain's answer on it through a row reader to 128 numbers (its own readers, not the brain's).
2. 2 layers of attention among all its rows, the flat inputs and the brain's summary as rows too, so that the mega's row can
   be read against the enemy's row ("he is nearer to it than I am"). Where two place rows, or two area rows, look at each
   other, that pair's numbers from the pair table enter the look (decided W-114, `TABLES.md` section 7).
3. One look from that over the read events.
4. The memory, 1024.
5. From the memory and each row's 128 numbers: a score for "no destination", each item row and the enemy row. The shares are
   those scores through a softmax. **No dice:** the shares are used as they are.
6. From the memory: the signal, 64 numbers, bounded.

In 3.1 the place rows are context only: they get no share. In 3.2 they join step 5 (decided W-083). **The head chooses over
places; it never chooses an area first** (decided W-114): the area rows are context to it. Because step 5 scores a row
from the row's own numbers with shared weights, adding rows of a kind adds no weights.

## 4. What it gives

| Output | To | What the hands do with it |
|---|---|---|
| Scores over [no destination, each item row, the enemy row], and the shares made from them | Hands | Their own look over the rows starts from the head's scores, each live row's held at a floor (W-113; `HANDS.md` section 3), not from the log of a share: a share near zero would give a score far below the rest that the hands' own scores could not climb out of within a tick, and a share of exactly zero (a masked row) no number at all |
| The signal, 64 numbers | Hands | Into their memory and straight to their outputs |

Between ticks the hands keep the last scores, shares and signal.

## 5. How it learns

- **By pay, through the hands** (decided W-083). The head rolls nothing, so it has no chance of its own to score. The hands'
  chances depend on the shares and the signal; the one loss for head and hands pushes the head's weights through that
  dependence. The critic's parts are summed into one number a frame. **The hands' pull toward the teacher does not pass into
  the head** (decided W-113): in that term the scores, shares and signal the hands read are cut from the gradient, so the head
  is never taught to point where the hands are easiest to match to the teacher. Pay's gradient passes as above.
- **The teacher's pull, in the meld** (decided W-113): the student's shares are summed into the teacher's classes and the sums
  are pulled toward the teacher's target odds, taken without its random numbers (measured W-088: sharply peaked, median top
  probability 0.990). The teacher's goal output has 17 choices (`teacher/policy_shape.py:4`, named in `game/game_base1_aim.py:42-43`: none, mega, red armor, rocket,
  rail, lightning, two yellow armors, the enemy, and eight of the pros' holding places); with `HOLD_TARGETS` false
  (`settings/game.toml:127`) the eight holding places are scored -10,000 (`teacher/torch_policy.py:306-309`), so 9 are live.
  The classes: "no destination" takes the "no destination" row **and every row the teacher has no target for** (decided W-113:
  the teacher picks such things up on the way with no target set); each kind the teacher has takes every pad of that kind (where
  a map has two rocket pads, both; the teacher itself walks to the one with the shorter way in seconds from his standing point,
  `game/game_targets_route.py:159-162`; the two yellow armors are two targets, the map's first and second yellow,
  `game/game_setup_arena.py:283-284`); "the enemy" takes the enemy row. So the pull is whole, says nothing about which row
  without a target gets the share, and the teacher beside the seat always has a class to stand on. Measured on the ten maps
  (W-110): 23 to 32 map rows and 4 dropped-weapon rows a map, of which 6 to 8 are pads of a kind the teacher has a target for.
  This pull fades first, with turn and pitch. **The signal has no teacher.**
- **The teacher beside the seat is kept on the student's top row,** so the teacher's hands advise for the choice the student
  made; on a row with no teacher target, the teacher stands on "no destination".

**Corrected 12-09:** this page first said "the teacher's 65 targets". That was wrong (65 is the count of the teacher's
attention tokens). Decided since (W-113), above.

## 6. What must not happen, and how it is seen

| Risk | Read at every check |
|---|---|
| The shares go flat (everything a little) | The shares' spread: the top share's median, and the count of rows above 0.1 |
| The shares flicker | How often the top row changes a second, beside the teacher's (3.0d re-reads 5 times a second) |
| The hands ignore the head (Gemini's passenger) | The distance between the hands' own weights and the head's shares; and his record with the shares frozen for a second against live |
| The signal carries nothing | His record with the signal zeroed in a check |

No limit is set on any of these (decided W-096); they are read.

## 7. Tests (rule 8)

- No dice: the same inputs and memory give the same shares to the bit.
- No hold: the shares at one tick do not enter the next tick's scores except through the declared "own last shares" input and
  the memory; with both reset, the tick equals a first tick.
- A masked row gets a share of exactly zero.
- The shares sum to one over [no destination, the item rows, the enemy row].
- Gradient reaches the head from the hands' pay loss, and none reaches the brain. The hands' pull toward the teacher leaves every
  head weight's gradient at zero (W-113).
- The classes of the pull (W-113): on each map every one of the student's rows falls in exactly one of the teacher's 9 live
  classes, every row of a kind the teacher has no target for in "no destination"; the summed shares sum to one; printed a map.
- A row near zero share does not sink the hands' look: with the head's scores of one live row set far below the rest, its
  starting score in the hands' look is the floor (W-113).

## 8. Set by hand, and what would show each wrong

| Set | Wrong if |
|---|---|
| 5 ticks a second | He is late onto an enemy who comes into view: the hands' own look should cover it; read the delay from sight to the enemy row leading the hands' weights |
| Memory 1024 | The shares do not use the events: the same choice early and late against an opponent with a habit |
| Signal 64 | Zeroing half of it costs nothing in a check |
| "No destination" as one row | He stands still when it leads; read his speed while it leads |
| The floor under a live row's score in the hands' look (W-113; a value of the settings file, its size not yet set) | The hands' weights almost never leave the head's top row in the 200 ms between ticks, also when an enemy steps into view (floor too low); or they sit far from the shares most of the time (too high) |

## 9. Later, with no change of shape

3.2: the place rows get shares (the "where"; over places, never an area first, W-114), and the brain's forecast of what follows at a place is on them. Later still, his
call: a slow random lean on the signal so that he tries things that last. Neither is in 3.1.

## 10. Open on this page

- The floor's size, and whether it is set as a distance below the top row's score or as a lowest score.
- Where the pull puts the teacher's odds on a kind the map does not have (a rail target on Lost World): the teacher's network
  does not mask such a target, and on the map it leads nowhere (`game/game_setup_arena.py:344`: its route goal is -1); the
  student has no row for it.

**Closed (W-114):** the head reads the weapon rows as rows, not his own weapons as flat inputs; nothing weighs them (decided by
the design session).
