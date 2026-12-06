# The long-term plan for strategy

Written 2026-12-05 from what the owner decided and said that day and from the first repository's records. Each line says whether
it is **decided** (his word), **proposed** (put to him, not yet answered) or **open** (his to decide, no proposal accepted).
Sources, all in the first repository (`C:\Users\dacla\Documents\gh\BobbyBones`): `docs/design/PROPOSAL_2026-12-05.md` Part 3 and
its status block; `docs/PLAN.md`, "Generation 3: the order, and what 3.2a has to carry"; the other agent's plan it summarises
(`docs/runs/2.6/BRIEF.md`, `docs/design/NO_SPAGHETTI_ROADMAP.md`); `docs/HISTORY.md`, entries of 2026-12-05; `docs/research/`.

## What strategy has to become (the owner's words)

- The teacher's strategy is not the aim: "the existing strategy network sucks"; "you keep reverting to just preserving the
  existing network ... that is not enough. The meld needs to be forward looking for what we know we want strategy to accomplish."
- What he named: **chasing the enemy**, **holding a position**, **delaying and denying items**. "If it requires a separate full
  meld to do so this is not going to work."
- The three roles: "hands shoot aim and move, head decides what strategy to execute and sends that to the hands to do. the brain
  is responsible for 'knowing' the game state."
- The game, in his three lines (`CLAUDE.md` rule 16): stack, position and weapons largely decide a fight; a fight in the open with
  equal stacks is a coin flip, so being good is making it uneven first and leaving the ones that are not; to win he has to play
  to not lose.
- Chip and zoning damage are a sign of progress to look for, not the goal. The only goal is winning games.
- Learned, never dealt: a behaviour is brought out only by making it pay and giving him the inputs for it (`CLAUDE.md` rule 14).

## Where the teacher's strategy stands (read from the first repository's code on 12-05)

- "Where to go" is a sum of parts trained apart: the main network's 17 target scores, the item picker, the fight lever, the slow
  plan's pull. They have been measured pointing opposite ways.
- The 17 targets are: none, five items, two armors, "the enemy", and eight holding places taken from the pros' games. "The enemy"
  leads to the item or holding place nearest his believed position, not to him.
- Nothing pays for holding a place or denying an item: every place and pressure pay is zero.
- He trains against himself (half his games), his own last few hours (38%) and a few older versions (12%).
- Nothing he is given about the opponent lasts beyond the opponent's current life, except his own memory.

## Step 1: the meld (3.1) gives strategy its room. Decided.

The meld does not make him better at strategy. It builds the one network that strategy can then be taught in, without another
meld. What it has for that from its first update:

| For | What the student has | Status |
|---|---|---|
| One decider | One head (1024, 5 times a second) in place of the summed parts; head and hands trained together by pay | Decided |
| Goals he could not choose before | The goal is a pick from a **list of candidates held as data**: every item place the map has, the map's zones (16 to 24), and **the enemy's believed position with a real route to it**. A new kind of goal is a new row, not a new output | Decided |
| Chasing, holding, delaying | They are goals in that list, and the head reads every item timer, the clock and score, and its own last goal and how old it is | Decided |
| No pros' choices in his goals | The eight holding places and every input made from the pros' choices are dropped | Decided |
| How to play the goal | A learnt signal from the head to the hands beside the goal | Decided in outline; its form is a fork for the head's design page |
| Judging his choices fairly | A critic that sees the whole truth, in training only. The research's largest single effect (AlphaStar: 82% of games won with it, 22% without) | Decided |
| Knowing what is hidden | The brain (512), trained only on truth: where the enemy is and is going, his stack and weapons, the item timers | Decided |
| Looking back over the game | Brain and head read rows; the game keeps a list of the events he perceived this game (pickups heard or seen, sightings, frags, with their times) | Decided |
| Opponents with styles, later | A style input on the head and the critic, zero for now | Decided |
| New knowledge, later | New inputs enter at zero weight; new predictions are new brain outputs | Decided |

The teacher teaches only the part it knows: the student is matched to it only among the goals the teacher could choose. Every
other goal is open from the first update and taught by pay alone.

## Step 2: after the meld, what teaches strategy. Open, in the order proposed.

The proposal's warning, which stands: **the network alone will not give strategy.** It needs pay for the behaviours and opponents
that punish their absence. These are the first work after the meld.

| # | What | Why | Status |
|---|---|---|---|
| 1 | **Pay for holding a place and for denying an item** | Nothing pays for either today, so the goals the meld opens have no reason to be chosen. Every pay change states the equilibrium it leads to in self-play | Open: the form is the owner's |
| 2 | **Opponents that differ**: a wider league of each generation's best, and opponents trained to beat him | The research ranks this first for strategy (AlphaStar's league took its robustness measure from 6% to 62%); a small league of past selves is the setup that collapsed to one strategy elsewhere | Open |
| 3 | **League opponents play with their own settings** | "They suck" on the learner's settings; each saved network carries its own | Decided (in this repository's rules) |
| 4 | **The brain models this opponent** within a game and remembers past ones | The owner: "something the brain should be doing", after the meld. The event list and the rows are there for it | Decided as later work (`BACKLOG.md` B-1) |
| 5 | **The win-chance judge**: kept, refitted, or retired for win and loss alone with the critic's win part | The other agent's plan retires it; the first repository's rule required it | Open |

## The other agent's template, item by item

The owner: "My template for the strategy network from the other agent makes sense to me." Where this plan follows it and where
it differs:

| From the template | Here | Status |
|---|---|---|
| One 5 Hz strategy network replacing the summed parts | The head | Decided |
| A choice over places, not 17 slots (regions and item places with geometry: height, cover, exits, sightlines) | The candidate list. Zones and item places are in from the start; the geometry features of each row are for the head's design page | Decided in outline |
| An intent passed to the body (contest, hold, push, back off, watch an angle; the weapon to have ready) | A learnt signal beside the goal, not named intents. No study tests named against learnt intents in a competitive game | Differs; decided in outline |
| Forecasts as heads of the one network | Kept in the brain, a separate part trained on truth | Differs; decided |
| He sees his own last goal | The head reads its last goal and its age | Decided |
| Pickups on the way without a route part | A cue to the hands for small items close to his path | Not yet placed: a fork for the hands' design page |
| One value for the game, one for the body, one optimizer | One critic that sees the truth, with a part for each kind of pay; one optimizer for head and hands | Differs; decided |
| The judge retired for win or loss alone | Step 2, row 5 | Open |
| A wider league of frozen generations | Step 2, row 2 | Open |

## What would show this plan wrong

- After the meld and the pay, he still never chooses the goals the teacher lacked (the enemy's believed position, a zone): then
  the inputs or the pay do not make them worth choosing, and that is looked at before anything is added.
- He chooses them and loses more games: the pay is paying for the look of strategy, not for winning.
- The head's 5 choices a second cannot do what the teacher's 40 a second did (for example turning away from an item that has just
  been taken): a known open question from the first repository's plan.

## How this page is kept

A decision of the owner's changes its line here in the same commit as its `WORKLOG.csv` row. `STATE.md` points here and does not
restate it.
