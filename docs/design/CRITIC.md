# The critic (3.1)

**Status: revised 12-10 for W-113 and the review (W-110); for the owner's approval. Nothing here is built.** The review is
`docs/runs/3.1/GEMINI_REVIEW_pages.md`, the design session's answer `CLAUDE_REVIEW_pages_ref.md`, its code claims tested in
`GEMINI_REVIEW_pages_check.md`. The whole network is `STUDENT.md`; the decisions behind this page are `WORKLOG.csv` W-083,
W-096, W-110 (the review's points adopted), W-113 (the owner's six answers), W-114 (his and the design session's answers on this page's proposed lines). A line marked **(proposed)** is this page's own and
not yet decided.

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

The truth is given as tables of the same kinds as his senses (items, both players, weapons, places and areas with the pair
tables between them, `TABLES.md` section 7, W-114), with the truth's own
columns: no belief, no belief's age, no seen flags (an item: up, or its true seconds until back; both players' true place,
speed, facing, health, armor, weapons, ammo), so the critic reads the map the way the player does without his senses'
columns (changed W-110 from "the same tables filled with true values", Gemini's verdict taken; decided W-114: "yes").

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
| Items and stack | The item pays | About 87 s (discount 0.9998 a frame: the teacher's long value, `long_gamma`, `settings/train30.toml:150`) | Live |
| Fight | Damage dealt and taken, frags and deaths; "drops" and "rail" (W-114, below) | About 17 s (0.999: the teacher's hands' value, `gamma`, `settings/train30.toml:139`) | Live |
| The judge | The teacher's judge pay (41% of his pay in 3.0d) | Not yet chosen: the teacher's hands learn it at 0.999, in their one value of all pay (it is kept out of their long value: `WIN_LONG` is fixed off, `game/game_base2_win.py:132`); its item picker's value learns it with the item pays at 0.9998 (`settings/train30.toml:50`; `teacher/train/rollout30.py:46-47`) | Live in 3.1 only; deleted with the judge in 3.2 |
| The game's result | Win or loss | To the end of the game | **Learnt but pays nothing in 3.1,** so that it is ready when 3.2 makes the result the win pay |

**Every pay of the game's book goes to exactly one part** (W-110, the review's F-05), with a test that the parts' pays sum to
the frame's whole pay. The list is made from the game's book of pay terms when the critic is built, each live term named. The
teacher's own split does not give it: its groups (`teacher/fight22.py:38-50`) put "drops" (the zero-sum pay for picking up a
dropped rocket launcher, lightning gun or railgun, `game/game_weapons.py:65-75`, booked at `game/game_pay.py:317`) in none of
items, fight or win, and "rail" (the long-range rail pay, `RAIL_FAR_PAY` 0.2, `settings/game.toml:231`) in its items group,
while its hands learn "rail" only in their 0.999 value (the game keeps it out of the long value, `game/game_weapons.py:150-152`)
and "drops" in both. **"Drops" and "rail" go to the fight part** (decided W-114: "fight part").

Each part is taught the pay of its own kind that followed, at its own horizon. **The parts' advantages are summed into one
number a frame** for the one loss of head and hands (decided W-083), each scaled as the teacher scales it. Stated from the
teacher (W-110):

- **The look-ahead of each advantage** is the teacher's hands': lambda 0.98 a frame (`lam`, `settings/train30.toml:146`), for
  both its horizons (`teacher/train/ppo_prep30.py:95-114`). At the 17 s horizon that is 1 / (1 - 0.999 x 0.98) = 47.7 frames,
  1.19 s. (The teacher's item picker used 0.998 for an advantage of its own, `head2_lam`, `settings/train30.toml:61`; the
  student's head has none: it learns through the hands.)
- **The long part is capped as the teacher caps it.** The teacher adds to its 17 s advantage c times (the item pays' advantage
  at 87 s less the same pays' advantage at 17 s), and lowers c from 1 so that c times the mean absolute size of that difference
  is at most 0.5 of the mean absolute size of the 17 s advantage (`long_cap` 0.5, `settings/train30.toml:149`;
  `teacher/train/ppo_prep30.py:115-118`). The cap is on the mean absolute gap, not on its root mean square. How the same cap
  reads on the student's parts (the items-and-stack part's advantage against the others') is to be written when the critic is
  built.

Values are learnt as a spread over bands, not one number (decided W-114: "yes spread"): a moment that is "win big or lose big" then reads
differently from a quiet one, and the scale of a pay can change without the critic breaking.

## 5. In the meld

- **No teacher pull on the critic** (decided W-113; the owner: "the critic shouldn't learn the teacher"). There is no teacher
  value of the same pay and horizon to pull toward: the teacher's hands' value learns all pay at 0.999, its long value the item
  pays and "drops" at 0.9998 (`teacher/train/ppo_prep30.py:95-114`), its item picker's value the item pays and the judge's
  together at 0.9998. A critic that sees truth learns the student's own values from his games in a few updates, while the
  hands' pull holds his play near the teacher's. This replaces W-083's "this pull fades fastest"; the fade's order is now the
  head's shares with turn and pitch, then the rest of the hands (`MELD.md`).
- The teacher's values come from senses; this critic sees truth, so it should soon be better. That is the mark: its error
  against the pay that followed, beside the teacher's value's error on the same frames.

## 6. Tests (rule 8)

- Nothing of the critic is in a saved player: a player saved and loaded without the critic plays the same to the bit.
- No gradient passes from the critic's loss into the brain, head or hands through the memories it reads.
- Each part's target is the pay of its own kind: on a scripted round that pays only an item, only the items part's target moves.
- Every pay in exactly one part (W-110): on every frame of a test game the parts' pays sum to the frame's whole pay, and each
  live term of the game's book is named in one part's list.
- No teacher term: the critic's loss reads nothing of the teacher (W-113).
- The summed advantage equals the parts' advantages times their scales.
- The game's-result part adds exactly zero to the advantage in 3.1.

## 7. Set by hand, and what would show each wrong

| Set | Wrong if |
|---|---|
| The teacher's horizons | A part's error is flat across the game while its pay is not |
| The slow part at 5 a second | The fight part's error is much worse inside a meeting than outside |
| The parts' scales, the teacher's | One part's advantage is most of the sum's size nearly always |
| Lambda 0.98 and the long part's cap 0.5, the teacher's | The cap is reached on nearly every update (the long part is mostly cut), or the head's shares do not follow the item timers |

## 8. Read at every check

Each part's explained share of the pay that followed, beside the teacher's value's; each part's share of the summed
advantage's size; the game's-result part's accuracy at minutes 2, 5 and 8.
