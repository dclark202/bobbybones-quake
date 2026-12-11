# The critic (3.1)

**Status: for the owner's approval. Nothing here is built. Reviewed by Gemini 12-09; the changes that follow from it wait
for the owner's word (`docs/runs/3.1/CLAUDE_REVIEW_pages_ref.md`).** The whole network is `STUDENT.md`; the decisions behind this page
are `WORKLOG.csv` W-083, W-096. A line marked **(proposed)** is this page's own and not yet decided.

## 1. Its job

The critic says, every frame, how much pay is still to come from here. The difference between what came and what it said is
what tells the head and hands whether an action was better or worse than usual. **It exists only in training** and is its own
network: it shares no weights with the brain, head or hands, and nothing of it is saved into the player.

## 2. What it reads

It sees the whole truth (rule 11) and what he is committed to (decided W-096).

| Input | Why |
|---|---|
| The truth of both players: place, speed, health, armor, weapons, ammo, what each is doing | The value of a moment depends on what he cannot see |
| The truth of every item: up, or the seconds until it is back | |
| The clock and score | |
| The student's own memories (brain, head, hands), the head's shares and signal | Two moments alike in truth differ in value by what he is about to do |
| In the meld: nothing of the teacher | |

The truth is given as the same tables of rows as his senses (items, both players, weapons, places), filled with true values, so
the critic reads the map the way the player does. **(proposed)**

Later (3.3, with opponents that differ): which opponent he plays. Not in 3.1.

## 3. Its shape

1. Row readers and 2 layers of attention over the truth tables, at 5 a second.
2. A slow memory, 512, at 5 a second.
3. A light part every frame: the slow memory plus this frame's fast truth (both players' place, speed, aim, health) through two
   layers of 256, because a value is needed every frame and a fight changes within a tick.
4. One value for each part of pay.

## 4. The parts

| Part | Pays for | Horizon (the teacher's) | In 3.1 |
|---|---|---|---|
| Items and stack | The item pays | About 87 s | Live |
| Fight | Damage dealt and taken, frags and deaths | About 17 s | Live |
| The judge | The teacher's judge pay (41% of his pay in 3.0d) | The teacher's | Live in 3.1 only; deleted with the judge in 3.2 |
| The game's result | Win or loss | To the end of the game | **Learnt but pays nothing in 3.1,** so that it is ready when 3.2 makes the result the win pay |

Each part is taught the pay of its own kind that followed, at its own horizon. **The parts' advantages are summed into one
number a frame** for the one loss of head and hands (decided W-083), each scaled as the teacher scales it.

Values are learnt as a spread over bands, not one number **(proposed)**: a moment that is "win big or lose big" then reads
differently from a quiet one, and the scale of a pay can change without the critic breaking.

## 5. In the meld

- Each part is pulled toward the teacher's value of the same pay and horizon while the student's play is still the teacher's.
  **This pull fades fastest** (W-083): the critic must become the student's own before the hands' pull goes.
- The teacher's values come from senses; this critic sees truth, so it should soon be better. That is the mark: its error
  against the pay that followed, beside the teacher's value's error on the same frames.
- The game's-result part has no teacher.

## 6. Tests (rule 8)

- Nothing of the critic is in a saved player: a player saved and loaded without the critic plays the same to the bit.
- No gradient passes from the critic's loss into the brain, head or hands through the memories it reads.
- Each part's target is the pay of its own kind: on a scripted round that pays only an item, only the items part's target moves.
- The summed advantage equals the parts' advantages times their scales.
- The game's-result part adds exactly zero to the advantage in 3.1.

## 7. Set by hand, and what would show each wrong

| Set | Wrong if |
|---|---|
| The teacher's horizons | A part's error is flat across the game while its pay is not |
| The slow part at 5 a second | The fight part's error is much worse inside a meeting than outside |
| The parts' scales, the teacher's | One part's advantage is most of the sum's size nearly always |

## 8. Read at every check

Each part's explained share of the pay that followed, beside the teacher's value's; each part's share of the summed
advantage's size; the game's-result part's accuracy at minutes 2, 5 and 8.
