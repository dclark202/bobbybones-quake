# The long-term plan for strategy

Written 2026-12-05 from what the owner decided and said that day and from the first repository's records. Each line says whether
it is **decided** (his word), **proposed** (put to him, not yet answered) or **open** (his to decide, no proposal accepted).
Sources, all in the first repository (`../BobbyBones`, beside this repository): `../BobbyBones/docs/design/PROPOSAL_2026-12-05.md` Part 3 and
its status block; `../BobbyBones/docs/PLAN.md`, "Generation 3: the order, and what 3.2a has to carry"; the other agent's plan it summarises
(`../BobbyBones/docs/runs/2.6/BRIEF.md`, `../BobbyBones/docs/design/NO_SPAGHETTI_ROADMAP.md`); `../BobbyBones/docs/HISTORY.md`, entries of 2026-12-05; `docs/research/`.

## Decided 2026-12-09: the shape strategy is built in, and the order after the meld (`WORKLOG.csv` W-082 to W-096). Where the text below differs, this wins.

From two reviews (`docs/runs/4.0/CLAUDE_REVIEW.md`, `GEMINI_REVIEW.md`, `CLAUDE_REVIEW_ref.md`) and the owner's answers. The
network's shape is `STUDENT.md`; what it reads is `TABLES.md`.

- **What holds strategy back, in order:** who he plays (copies of himself), what pays (the judge is 41% of his pay), what the
  head is told (nothing about what a choice leads to, nothing lasting about this opponent), and how he tries things that last.
  Only the last two are the network's.
- **Built into the meld's network so that none of what follows needs another meld:** everything read as tables of rows; the
  brain answering per row; the hands weighing the rows themselves from the head's shares; the body as one joint choice with
  aim and fire read after it; a list of the game's events, 256 rows, read as a sequence with the brain taught to forecast what
  happens next; map knowledge as facts for every standing point; the critic apart.
- **The head names no intents.** Holding, denying and cutting off are a kind of row plus the brain's forecasts on it.
- **The stages.** 4.0, the meld: the shape, the teacher's game and pay; the place rows live for the brain. 4.1: the judge
  deleted, the win pay the result, the item pay the stack difference (decided 12-05), and with it the head's "where" weighing
  over the places and the brain's forecast of what follows at a place; `RAIL_FAR_PAY` deleted. 4.2: an opponent trained only
  to beat him first (the owner: "We should ty to train exploiters, but it hasn't worked in the past": the earlier attempts are
  read before one is designed), opponents with tilted pay only in checks, the critic told who he plays. Later, his call and not
  decided: a slow random lean on the head's signal; the event list carried across games.
- **A place's value** is an answer the brain gives on each place row from 4.1, from the fixed facts of the spot and the state of
  the game, taught from what happened. It is not a separate network.
- **Stated with it:** no published agent has been shown to learn one opponent's habits inside a real-time game at this scale;
  an opponent's rhythm exists only once opponents differ.

## Decided 2026-12-06: the head weighs the rows; no target is drawn (`WORKLOG.csv` W-022). Where the text below differs, this wins.

The owner: "Let's try it. This decides the strategy plan, and if it backfires we'll go back to what we had before."

- **No target is drawn.** The head (the slow memory, 5 times a second) reads the rows (each item, the enemy) and gives each a
  share of its attention, by weight, with no dice. The hands receive the rows' facts mixed by those shares, beside the head's
  learnt signal.
- **Each row carries its own route:** the seconds to it and the next step toward it. The hands no longer get one route to one
  drawn target.
- **The only dice are in the hands**, on what the game itself takes as input (the keys, the aim), at the rate each is really
  decided.
- **Why:** every earlier way of holding a drawn target failed or flickered (the 8-second lock; 1.7a's keep choice, trips 25 to
  81 a player-minute; 1.9a's fresh draw, 4.8 changes a second; 2.1b's stay value, never above chance; the kept random numbers,
  3.0b's 90 trips a player-minute with 91% abandoned). The assumption they shared is removed: that strategy is a label drawn by
  dice which then has to be held. AlphaStar, OpenAI Five and DeepMind's Quake III agent draw no such label; their dice are on
  game commands only.
- **He is read by** the attention shares (the network's own numbers).
- **In the meld** the teacher's target odds pull the head's attention shares, fading to zero (proposed; for the meld's page).
- **What would show it wrong:** the shares stay flat (no row clearly ahead), or he picks up fewer big items a minute than 3.0b.
  Then back to a drawn target, on his word.
- **Below, "a pick from a list" and "two picks (a what and a where)" now read as weights over the rows.** How the what and the
  where are weighed after the meld is proposed, not decided.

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

## Step 1: the meld (4.0) gives strategy its room. Decided.

The meld does not make him better at strategy. It builds the one network that strategy can then be taught in, without another
meld. What it has for that from its first update:

| For | What the student has | Status |
|---|---|---|
| One decider | One head (1024, 5 times a second) in place of the summed parts; head and hands trained together by pay | Decided |
| The hands keep a win-chance pay | Shots that land no damage but change the fight (zoning, denial) still need aim and pay off only through the win; the hands are never cut off from the win pay (the owner, 11-12: "I do not think that the hands need to have win chance pay entirely removed from them") | Decided; may be revisited by him |
| Goals he could not choose before | The goal is a pick from a **list of candidates held as data**. In 4.0 the rows are every item the map has and **the enemy's believed position with a real route to it**. A new kind of goal is a new row, not a new output | Decided; the rows of 4.0 on 12-05 evening (`WORKLOG.csv` W-015) |
| Chasing, holding, delaying | Chasing is in 4.0 (the enemy row). Holding, cutting off and denying come after the meld as **two picks: a what (an item, or the enemy) and a where (a zone, or straight to it)**; a place is never chosen alone (the owner: "'go to this place' is not a good option for the strategy network to output"). The zones then become rows the head reads, with facts measured from the map and the moment and no worth written by hand. 4.0's hands already take the goal as a what plus a route to a destination, and a test in 4.0's build shows a new row kind, a new input and a second pick can be added with his play unchanged. The head reads every item timer, the clock and score, and its own last shares and last signal from 4.0 on (no goal is drawn and nothing has an age to hold to: W-090; this line said "its own last goal and its age" until 12-10, W-110) | Decided 12-05 evening |
| No pros' choices in his goals | The eight holding places and every input made from the pros' choices are dropped | Decided |
| How to play the goal | A learnt signal from the head to the hands beside the goal | Decided in outline; its form is a fork for the head's design page |
| Judging his choices fairly | A critic that sees the whole truth, in training only. The research's largest single effect (AlphaStar: 82% of games won with it, 22% without) | Decided |
| Knowing what is hidden | The brain (512), trained only on truth: where the enemy is and is going, his stack and weapons, the item timers | Decided |
| Looking back over the game | Brain and head read rows; the game keeps a list of the events he perceived this game (pickups heard or seen, sightings, frags, with their times) | Decided |
| Opponents with styles, later | No style input is built (the owner, 12-05: "this can go"): an input fixed at zero is a part switched off, and one can be added later at zero weight without a meld | Decided |
| New knowledge, later | New inputs enter at zero weight; new predictions are new brain outputs | Decided |

The teacher teaches only the part it knows: the student is matched to it only among the goals the teacher could choose. Every
other goal is open from the first update and taught by pay alone.

## Step 2: after the meld, what teaches strategy. Open, in the order proposed.

The proposal's warning, which stands: **the network alone will not give strategy.** It needs pay for the behaviours and opponents
that punish their absence. These are the first work after the meld.

| # | What | Why | Status |
|---|---|---|---|
| 1 | **Pay for holding a place and for denying an item** | Nothing pays for either today, so the goals the meld opens have no reason to be chosen. Every pay change states the equilibrium it leads to in self-play | Decided 12-05: the item pay is the change in the stack difference (the enemy's pickups are charged to him at the rate his own pay); nothing pays for standing at a place. It lands in the run after 4.0, in the same change as the judge's exit (the judge already charges him for the enemy's stack, so 4.0 keeps 3.0b's pay) |
| 2 | **Opponents that differ**: a wider league of each generation's best, and opponents trained to beat him | The research ranks this first for strategy (AlphaStar's league took its robustness measure from 6% to 62%); a small league of past selves is the setup that collapsed to one strategy elsewhere | Open |
| 3 | **League opponents play with their own settings** | "They suck" on the learner's settings; each saved network carries its own | Decided (in this repository's rules) |
| 4 | **The brain models this opponent** within a game and remembers past ones | The owner: "something the brain should be doing", after the meld. The event list and the rows are there for it | Decided as later work (`BACKLOG.md` B-1) |
| 5 | **The win-chance judge**: kept, refitted, or retired for win and loss alone with the critic's win part | The other agent's plan retires it; the first repository's rule required it | Decided 12-05: retired (the owner: "let's do what we can to not ever see him again"). In 4.0 it stays as a temporary crutch and pays as in 3.0b ("he needs to go away after 3.1"); the critic's win part trains beside it on real results and pays nothing. In the run after, the judge is deleted and the win pay is the game's result, carried back by the critic's win part |

## The other agent's template, item by item

The owner: "My template for the strategy network from the other agent makes sense to me." Where this plan follows it and where
it differs:

| From the template | Here | Status |
|---|---|---|
| One 5 Hz strategy network replacing the summed parts | The head | Decided |
| A choice over places, not 17 slots (regions and item places with geometry: height, cover, exits, sightlines) | The candidate list. Zones and item places are in from the start; the geometry features of each row are for the head's design page | Decided in outline |
| An intent passed to the body (contest, hold, push, back off, watch an angle; the weapon to have ready) | A learnt signal beside the goal, not named intents. No study tests named against learnt intents in a competitive game | Differs; decided in outline |
| Forecasts as heads of the one network | Kept in the brain, a separate part trained on truth | Differs; decided |
| He sees his own last choice | The head reads its own last shares and last signal (`HEAD.md`; no goal is drawn and nothing has an age to hold to, W-090) | Decided |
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
