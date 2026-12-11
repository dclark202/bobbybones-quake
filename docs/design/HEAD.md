# The head (3.1)

**Status: for the owner's approval. Nothing here is built. Reviewed by Gemini 12-09; the changes that follow from it wait
for the owner's word (`docs/runs/3.1/CLAUDE_REVIEW_pages_ref.md`).** The whole network is `STUDENT.md`; what it reads is `TABLES.md`;
the decisions behind this page are `WORKLOG.csv` W-022, W-082, W-083, W-090, W-096. A line marked **(proposed)** is this
page's own and not yet decided.

## 1. Its job

The head decides what he is about: how much of his attention each thing on the map gets, and what to tell the hands about how
to play it. It names no intent and draws no target. It re-decides 5 times a second from scratch: **nothing holds a choice**
(the owner, W-090: the hold "has been gone FOREVER and should never be put back").

## 2. What it reads

| Input | From |
|---|---|
| Every item row, the enemy row, every place row, the weapon rows, with the brain's answer on each | `TABLES.md`; `BRAIN.md` section 4 |
| The brain's summary of the enemy, its memory, the read events and the forecast of the next events | `BRAIN.md` section 4 |
| The flat inputs for the head: his own stack, weapons and ammo, the clock, the score, the game left, the timers | `TABLES.md` section 8 |
| Its own last shares and last signal | Itself |

It alone, with the brain, sees the timers, the forecasts and the events (decided W-083). It does not read the hands' memory
(decided W-096).

## 3. Its shape

1. Each row's columns and the brain's answer on it through a row reader to 128 numbers (its own readers, not the brain's).
2. 2 layers of attention among all its rows, the flat inputs and the brain's summary as rows too, so that the mega's row can
   be read against the enemy's row ("he is nearer to it than I am").
3. One look from that over the read events.
4. The memory, 1024.
5. From the memory and each row's 128 numbers: a score for "no destination", each item row and the enemy row. The shares are
   those scores through a softmax. **No dice:** the shares are used as they are.
6. From the memory: the signal, 64 numbers, bounded.

In 3.1 the place rows are context only: they get no share. In 3.2 they join step 5 (decided W-083). Because step 5 scores a row
from the row's own numbers with shared weights, adding rows of a kind adds no weights.

## 4. What it gives

| Output | To | What the hands do with it |
|---|---|---|
| Shares over [no destination, each item row, the enemy row] | Hands | Their own look over the rows starts from these (`HANDS.md` section 3) |
| The signal, 64 numbers | Hands | Into their memory and straight to their outputs |

Between ticks the hands keep the last shares and signal.

## 5. How it learns

- **By pay, through the hands** (decided W-083). The head rolls nothing, so it has no chance of its own to score. The hands'
  chances depend on the shares and the signal; the one loss for head and hands pushes the head's weights through that
  dependence. The critic's parts are summed into one number a frame.
- **The teacher's pull, in the meld:** the shares are pulled toward the teacher's target odds, taken without its random
  numbers (measured W-088: sharply peaked, median top probability 0.990). The teacher's live targets are matched to the rows by
  the pad they name. This pull fades first, with turn and pitch. **The signal has no teacher.**
- **The teacher beside the seat is kept on the student's top row,** so the teacher's hands advise for the choice the student
  made.

**Corrected 12-09:** this page first said "the teacher's 65 targets". That was wrong (65 is the count of the teacher's
attention tokens). The teacher's goal output has 17 choices of which far fewer are live, and most item rows have no teacher
target; how the pull treats those rows is decision 1 of `docs/runs/3.1/CLAUDE_REVIEW_pages_ref.md`.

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
- Gradient reaches the head from the hands' loss, and none reaches the brain.
- The match between the teacher's targets and the rows: each of the teacher's live targets on each map names one row or "no
  destination"; printed a map.

## 8. Set by hand, and what would show each wrong

| Set | Wrong if |
|---|---|
| 5 ticks a second | He is late onto an enemy who comes into view: the hands' own look should cover it; read the delay from sight to the enemy row leading the hands' weights |
| Memory 1024 | The shares do not use the events: the same choice early and late against an opponent with a habit |
| Signal 64 | Zeroing half of it costs nothing in a check |
| "No destination" as one row | He stands still when it leads; read his speed while it leads |

## 9. Later, with no change of shape

3.2: the place rows get shares (the "where"), and the brain's forecast of what follows at a place is on them. Later still, his
call: a slow random lean on the signal so that he tries things that last. Neither is in 3.1.

## 10. Open on this page

- Whether the head reads the weapon rows as rows or only his own weapons as flat inputs. **(proposed: as rows; nothing weighs
  them.)**
