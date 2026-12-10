# 3.1 review: the student as it stands, and a plan for strategy

**Status: a review for the owner to cross-check with another model. Nothing here is decided and nothing is built.** Written
2026-12-09 (`WORKLOG.csv` W-079). Each recommendation is given in two parts, in this order: what is right if everything were
built from nothing, then what it costs here (rule 1).

## 0. The short version

1. **There is no student yet.** No file of the new network or its trainer exists, and the four pages that must come before code
   (brain, head, hands, critic) are not written. What exists is the meld's page with its forks decided, the game side the
   student will read (907 named inputs in 44 groups, the ways between any two points, the aim's dice, the slide inputs), and
   the teacher. Section 3 is the design as decided, proposed and open.
2. **The meld as planned does fix the Frankenstein network.** Section 2 shows what that network is in 3.0d's own numbers: his
   target is a sum of four parts of sizes 13.5, 14.1, 10.0 and 1.0, two of them pointing opposite ways. Section 4 lists eight
   things I would change or settle before the pages are written. The largest: the hands should read the rows themselves, with
   the head's shares as a starting weight, in place of one pre-mixed row.
3. **Strategy is not held back by the list of places.** It is held back by four things, in this order: who he plays (copies of
   himself), what pays (a judge that pays 41% of his pay, much of it at the moment of a pickup), what the head is told (nothing
   about what each choice leads to, nothing lasting about this opponent), and how he tries new things (25 ms dice cannot try a
   15-second idea). Only the last two are the network's. Section 5 gives the design and the stages.
4. **What 3.1 has to carry so that none of it needs another meld** is short (section 5.6): everything is read as tables of rows
   of any length; the brain answers per row; the hands read the rows themselves; the body is one joint choice; a list of
   events that outlasts a life; the critic apart. Everything else can enter later at zero weight.

## 1. What this rests on

**Read for this review, in code:** `teacher/torch_policy.py` whole (the network's one frame, `Policy.step`);
`teacher/head2.py` and `head2_torch.py` whole (the item picker); `teacher/train/move_aim.py` whole; the heads of
`slowplan.py`, `fightnet.py`, `belief.py`, `attn.py`, `btoken.py`; where the rollout adds the pull and the lever
(`teacher/train/rollout_step30.py` 277-327, those lines only); `game/inputs_declared.py` (the groups and their sizes, by
running it); the layouts and weight counts inside 3.0d's end save (`data/runs/duel_gru_3_0d/keep/policy_end_30d.pt`);
`settings/train30.toml` (the sizes and discounts).

**Read in documents:** `STATE.md`, `WORKLOG.csv` W-015 to W-078, `BACKLOG.md`, `DEVIATIONS.md`, `docs/design/MELD.md`,
`MELD_FROM_3.0D.md`, `STRATEGY_PLAN.md`, `FIGHT_PLAN.md`, `WHERE.md`, `docs/BRIEF_3.1.md`, `docs/research/BOTS.md` sections
9 to 14, `DUEL_STRATEGY.md` parts 3 to 5.

**Numbers:** 3.0d's last training row (`data/runs/duel_gru_3_0d/metrics.jsonl`, the run's update 245, its hundredth). They
are training games, not check games. I read the fields by their names; **I did not re-read the code that computes each
field**, so each is "the trainer's readout named X", not a quantity I have verified.

**Not read:** the brain's and the attention part's bodies; the fight lever's lesson; the game's target code; any of the first
repository. The outside work in section 5.2 is from a research read made for this review plus what `BOTS.md` already records;
where a number comes from a paper's abstract only, it says so.

## 2. The teacher: what "Frankenstein" is, in its own numbers

3.0d's end holds 3.98 million weights in its main network (the save's `model`), plus the fight lever and the win value kept
beside it. By part:

| Part | Weights | What it does in a frame (`Policy.step` and the rollout) |
|---|---|---|
| Fast memory (GRU 512) and its encoder (907 to 256 to 256) | 1.18 M + 0.30 M | The hands. One output layer (`pi`, 74,385 weights) gives all 145 scores of 13 outputs |
| Attention part (65 tokens, width 96, 4 heads) | 0.26 M | Added to the encoder's output through a "door" layer; carries the brain's 69-number answer as one token |
| Brain (GRU 256, 5 times a second, reads 684 inputs) and its four readouts | 0.77 M + 0.29 M | Trained on truth. Read by the item picker and, as the token, by the hands |
| Item picker (GRU 256, 5 times a second) with the slow plan and a tracker inside it | 0.82 M | Reads the brain, the readouts, 68 of his inputs **and the hands' memory**; gives 17 target scores |
| Movement network (66 to 256 to 256 to 17) with its door, gate and motor layers | 0.09 M + 0.09 M | Adds into the hands' memory input on every frame with a way, and onto six outputs' scores |
| Movement-and-aim part (3.0d) | 0.09 M | Adds to the keys' scores, then to turn and pitch reading the keys that will play, then to fire |
| Fight lever, win value, side lessons | separate | One number on "the enemy"; values; lessons on the hands' memory |

**His target is a sum of four parts trained apart.** The trainer's readouts at the last update (`pull.parts`, `head2.cos`,
`fight.lever.sizes`, `d30.en_pull`, `d30.en_lever`):

| Part of the 17 target scores | Size | |
|---|---|---|
| The hands' own scores | 13.54 | |
| The item picker's scores, added at full | 14.11 | Its direction against the hands' (`head2.cos`): **-0.51**. They point opposite ways |
| The slow plan's pull (2 x the log of its own forecast) | 9.96 | On "the enemy" its average is **-5.59**: it pushes him off the enemy |
| The fight lever on "the enemy" | 1.01 | Average -0.60; ahead on stack -0.11, behind -1.12 |

What that sum does in play (same row): 61.2 trips a player-minute, 89.4% abandoned; 45.7% of his target changes go back
within 2 seconds (`plan.changes.back_2s`). His target is "the enemy" 8.6% of the time in training (12.1% at the end check).
Frags: lightning 90%, rockets 7%, machine gun 2%, plasma 1%, **rail 0%**; the rail is in his hand 0.32% of the time. His pay
by size: the judge 41.1%; damage, frags and deaths 45.0%; items 13.7%.

Other seams the meld removes: the movement network's door (size 8.81, `unify.door_norm`) and its gate and motor adds (0.20,
0.46); the movement-and-aim part's adds (aim 0.170, keys 0.018, fire 0.0045, root mean square); the item picker's plan into
the hands at gate 0 (`head2.gate` 0, `head2.mix` 0, `head2.add` 1: the only live path from picker to hands is the target
scores); a weapon part frozen at zero (`h2_wadd` 0); two values on the hands, one on the picker, two on the lever, all
reading only what he senses; three outputs that do nothing (8, 11, 12; `DEVIATIONS.md` 4).

**3.0d's lesson for the meld.** Paying the item picker for fights (the card's F) and making "the enemy" lead to the enemy
took his share on the enemy from 3.8% to 12.1% and the record to 172-28 in 100 updates, with no change to the network's shape.
So the old shape was not what stopped him choosing fights: the pay's routing and the meaning of the choice were. That is
evidence for section 5's ordering.

## 3. The student as it stands

### 3.1 Decided (the owner's word; `MELD.md` 7, `STRATEGY_PLAN.md`, `BRIEF_3.1.md`)

| Part | What is decided |
|---|---|
| The meld | A fresh network, taught by all of 3.0d's end, playing its own games from update 0. The teacher sits beside each student seat on the student's frame, kept on the row the student's head weighs most. The pull on every output fades to zero on the clock. The game and pay are the teacher's, the judge included. Judged by games against the teacher, each seat under its own settings, with a second record against a save he never trains against |
| Brain | 512, trained only on truth, reads rows (the event list). Trained on teacher-played games before update 0 |
| Head | One network, 1024, 5 times a second. Gives each row (every item pad, the enemy, "no destination") a share by weight; no dice. Sends the hands a learnt signal. Reads every item timer, the clock and score, its own last goal and its age |
| Hands | 512, 40 times a second, no movement network. Get the rows' facts mixed by the shares, the shares themselves, and the signal. Movement, aim and fire decided together in the hands' own outputs (W-058) |
| Critic | Its own network, sees the truth, training only, a part for each kind of pay. Its win part trains on real results and pays nothing in 3.1 |
| The rest | Layer normalisation. Inputs by name and group. Each row carries its own route (seconds, next step). No holding places, no style input, no kept draw. Nothing locks him out of a weapon he owns. Hearing's "coming or going" and the seven slide inputs by name from update 0 |
| The addable test | A dummy row kind, a dummy input and a second weighing are added and his play is identical |

### 3.2 Proposed, not decided

- The body as one output over every key combination (walk included: 54), then turn and pitch read with that body, then fire
  read with both (`FIGHT_PLAN.md` 5; `MELD.md` 8.3 for how the pull works under it).
- Movement keys pulled on the enemy row too, now that the teacher's way there leads to the enemy (`MELD.md` 8.4).
- No key budget and no input for it (`MELD.md` 8.1).
- Each item row also holds the enemy's seconds to it and whether the way crosses his line of fire; the enemy row holds the
  brain's forecast of a fight started now (`FIGHT_PLAN.md` 5).

### 3.3 Not designed at all

The four pages. Concretely, nothing yet says: what a row holds, column by column; how the rows are encoded and by whom; what
the signal is (width, how the hands take it in); what the brain's lessons are in the new shape; what the critic reads and
which parts it has; which of the 907 inputs the student keeps and in which groups; how long the head's learning window is;
the fade's length; where the code lives. `MELD.md` sections 2 and 3 still describe 3.0c's teacher and are overruled in
places by the block added for 3.0d.

### 3.4 What exists in code that the student will stand on

`game/` declares every input once with its group, sense, unit and measured average and spread (907 inputs, 44 groups; three
groups, 133 inputs, are the teacher's only and leave). `game/ways_between.py` and `enemy_way.py` give a route between any
two standing points and to the enemy's believed place. `game/aim_dice.py` and `keys_will_play.py` are the draw with a memory
and the keys that will play. None of this reads a row table yet: the item inputs are fixed slots (49 + 20 + 105 inputs in
"items", "more items", "small items"), so the row tables are new game code.

## 4. The meld as planned: what I would change or settle first

1. **The hands should read the rows themselves; the head's shares should be their starting weight, not a pre-mix.**
   *Right from nothing:* each frame the hands weigh the rows by their own look at them plus the log of the head's share, and
   take in the result. The head still decides (a row at share zero cannot be looked at; a row at share one is the only one),
   the head's shares stay his readable choice, and the pull on the shares is unchanged. But the hands can then aim at the
   enemy row while the head has the mega on top, glance at a small health by their path (the fork `STRATEGY_PLAN.md` leaves
   "not yet placed"), and are never handed the average of two routes that point opposite ways, which `MELD.md` 3.5 already
   names as a fault and patches by also passing the shares. This is how AlphaStar's and OpenAI Five's action parts read their
   units. *Cost here:* an attention step in the hands at 40 a second (the teacher already runs one over 65 tokens every
   frame), and the hands' page written for it.
2. **The enemy is a table of one row, not a special row.** Later he becomes several rows (where the brain expects him in 2
   seconds, where he will next appear, the item he is headed for). If 3.1 wires "the enemy" as one fixed slot, that is a
   change of shape later. *Cost:* none beyond writing it so.
3. **The brain answers per row.** Today the brain's answer reaches the deciders as one 69-number token. What strategy needs
   later is a number beside each choice ("his seconds to this item", "who gets there first", "a fight begun here ends how").
   The path for that (the brain gives a few numbers for every row; the head and hands read them as columns of the row) has to
   exist in 3.1 even if it carries only two or three columns, because adding a column later is free and adding the path is
   not. *Cost:* the brain becomes a row reader with a per-row output; its lessons for those columns need per-row truth labels
   from the game.
4. **The three measurements decided on 12-06 were for 3.0c's end and have not been made on 3.0d's** (`MELD.md` 6 and 7.8):
   how peaked the target odds are without the random numbers, and how far the hands' odds differ between two targets on the
   same frames. Both decide whether "the teacher on the student's top row" teaches anything. With a pull of size 10 inside the
   odds I expect them peaked, but that is a guess and rule 3 wants the number. Minutes of machine time, on his word.
5. **The teacher's aim shakes, and the meld pulls the student's turn odds to it.** 3.0d's end: turn spread 5.30 against 4.45,
   the fastest turn step the most likely on 40% of frames against 26%. `MELD.md` pulls turn and pitch "same steps" for the
   whole fade. The student's joint choice may or may not shed it; nothing in the plan makes it. *Right:* settle the hand
   question (his play test, then his word) before the meld's card, because a pull toward a shaking hand is a lesson in
   shaking. *If it is not settled first,* the card should carry a wrong-if line on the student's turn spread and the pull on
   turn should be the first to fade.
6. **The teacher is still mostly a collector on the head's rows.** The enemy row's teacher odds carry a -5.6 pull and a -0.6
   lever. The shares are pulled to those odds. The fade ends it, and the fights the student chooses for himself are paid from
   update 0, so this is a known cost and not a fault; but it argues for a short fade on the shares and a longer one on the
   hands, and the page should say so. (The decided faster fade is on the values only.)
7. **The check's seat settings (`BACKLOG.md` B-11) must be fixed before 3.1's first check.** The teacher is the yardstick and
   an opponent; it must play under the target rules it trained with. In 3.0d it made no clear difference (171-29 against
   172-28), but a yardstick that plays another game is a rule 10 fault.
8. **Everything changes at once, and the record cannot say which part failed.** That is right (rule 5: a unit opens together),
   and `MELD.md` 4's readouts are the answer: agreement with the teacher per output, the shares' spread, big items a minute.
   Two to add: the hands' weights over the rows (point 1), and each brain lesson's error beside the teacher's brain on the
   same frames, so "the brain does not know yet" is told apart from "the hands do not act on it".

Smaller points. The weapon key needs a place in the hands' chain (I would put it beside the body, before the aim, with fire
reading it). The head's learning window: the teacher's item picker learns through 48 of its ticks (9.6 seconds, one rollout);
the student's head will have the same limit unless the trainer changes, and section 5 leans on the event list for anything
longer. The critic's parts need the teacher's five values mapped by pay and discount (0.999 and 0.9998 a frame) before the
critic's page can say which are taught.

## 5. Strategy: the plan

### 5.1 What strategy is in this game, and where he stands

From `DUEL_STRATEGY.md` (the guides, distilled) against what the network is given and can express today:

| The play | What it takes | Today |
|---|---|---|
| Fight only when it is uneven; leave the even ones | His stack and weapons against the enemy's believed ones; a forecast of this fight; a way out | Stack and belief exist. No forecast of a fight reaches a decider as a number about a choice. He does respond to stack already: headed for the enemy 16.3% of readings when ahead, 2.5% behind |
| Time the big items; arrive first | Belief timers; his seconds against the enemy's seconds to each | Timers exist. The enemy's seconds per item do not (proposed) |
| Damage him at his pickup, then leave | Where and when the enemy will be: his pickup is the predictable arrival | The brain forecasts his place 1, 2, 4 seconds ahead and his next target; it reaches the hands only inside one token |
| Rockets at doorways and items, rail from height at range | Fights that happen at range and at known arrivals | They do not happen: two collectors meet at lightning range. 90% of frags are lightning, rail 0% |
| Hold a place that covers the next spawns | Places as things he can choose, with what they see | Not in 3.1 (decided: after the meld, as a what and a where) |
| Learn this opponent: his routes, his weapon, whether he runs or pushes | A memory of this game's events and opponents who differ | No memory beyond the GRUs; every opponent is himself or an older self |
| Be unpredictable | A reason to be: an opponent who predicts him | None |

The owner's three wants map onto this as: **responding to the game** is rows 1 to 3; **strategic rocket and rail use** is rows
3 and 4, and is mostly a result of where and when fights happen, not a weapon choice to be added; **learned enemy
behaviours** is rows 3 and 6.

### 5.2 What outside work shows

A research read was made for this review by a worker (papers fetched and read; its report is the source of every number in
this table that `BOTS.md` does not already hold). **I have not re-read the papers myself;** "figure" means the worker took
the number from a figure of the paper, "summary" that only an abstract or summary was read.

| Finding | Source and number | How sure |
|---|---|---|
| The strongest agents are flat: no strategy label, no named options. Their strategy variety came from people's games, not from the network's shape | AlphaStar (Nature, figure 3e): test rating 149 with no human data, 1,540 with it and its build-order conditioning. OpenAI Five: one flat memory, no hierarchy experiment reported | Sure. It is also why this project cannot copy their route: rule 13 |
| The one two-speed agent in an arena shooter did gain from its slow part, which gives a prior the fast part draws from | DeepMind's Quake III agent: 37 flags a match with the two speeds against 23 without, on its two-player task; base camping appeared only with it | Fairly sure; the two arms also differ in memory |
| Where a hierarchy helps, the gain is from trying things that last longer, not from the named choices | Nachum et al. 2019: flat agents given longer-lasting exploration matched hierarchical ones on all but two tasks; training on named high-level actions had "negligible effect" | Summary only; walking mazes, not games |
| No ablation was found in which options, goals or a manager and worker helped in a competitive game | Option-critic, HIRO, feudal, HiPPO | Nothing found; that is absence of evidence, not a result against |
| A critic that sees the opponent's truth is the best-supported single part | AlphaStar (figure 3k): 82% of games won with it, 22% without. Hide and seek: without it training never passed stage 3 of 6 | Sure |
| Predicting the opponent's hidden state and giving that to the policy changed play against particular strategies. It is the only measured form of "responding to this opponent" found in a real-time game | ROA-Star (2023, StarCraft): against four fixed-strategy opponents 54 to 60%, 50 to 56%, 22 to 52%, 48 to 58%. Whole method against AlphaStar's league at equal training: worst-case win rate 1% to 44% | The paper was read. Its predictor was trained on people's games, at a scale far above one PC |
| Nothing found shows an agent learning one opponent's habit inside a real-time match through a part built for it | Small gridworld results only; the one large "adapts without learning" agent (AdA) is 265 to 533 million weights on cooperative tasks | A gap in the evidence |
| Opponents trained to beat him are what make strategy robust, and plain self-play forgets | AlphaStar (figures 3a to 3d): the population measure 6% with main agents only, 35% with exploiters of the main agent, 62% with league exploiters. Plain self-play's worst win rate against its own past selves: 46% | Sure |
| Exploiters lose their bite late unless each is held to one strategy | ROA-Star's report on AlphaStar-style exploiters | The paper's own claim |
| A cheap exploiter exists for a 1v1 duel game | "Minimax Exploiter" (2023, For Honor): the exploiter is also paid by the frozen main agent's own value falling. 11 exploiters in 24 hours against 9; the main agent trained with them beat the plain one 80.26% of 1,000 duels | One industry paper |
| Truth works as a lesson, not as an input | Arnold, UNREAL (`BOTS.md` 10) | Sure of the direction |
| No result found of search or a learnt model of the game winning in real-time play with hidden information | The 2025 to 2026 work is turn-based | Nothing found |
| Nothing published since 2023 on a learnt arena-shooter duel agent that plans around item timing | The nearest is still the 2020 ViZDoom duel population on one machine, below expert human level | Nothing found. This project is not following a recipe |

What this does to the plan: it supports no named intents (W-022), the critic, the brain's forecasts fed to the deciders, and
opponents first. It makes limit 4 below (trying things that last) the best-supported reason for any slow part at all. And it
says plainly that learning *this* opponent inside a game is unproven anywhere at this scale; section 5.4 treats it as
something to measure, not something to count on.

### 5.3 The diagnosis: four limits, in order

1. **Who he plays.** Two copies of one collector never punish each other. Timing, holding, rail at range and reading an
   opponent are each worth nothing until someone makes their absence lose. No network shape creates that.
2. **What pays.** The judge is 41% of his pay and pays stack when an item is taken. Decided already: it goes in the run after
   3.1, with the item pay becoming the change in the stack difference.
3. **What the head is told.** It will know the state (timers, stack, belief). It will not know, for any choice, what that
   choice leads to; and it will know nothing of this opponent beyond what a GRU holds across a learning window of 9.6
   seconds.
4. **How he tries new things.** Every die in the design is in the hands: keys held 100 ms, an aim lean that keeps 82% of
   itself a frame. A new way of playing that takes 15 seconds to pay off (wait above the mega, hit him as he arrives) is never
   tried as a whole; it can only be drifted into. The big laboratories drifted with thousands of years of games; one PC plays
   about 84 days of game time in a ten-hour run.

Limits 3 and 4 are the network's, and they are what the rest of this section designs. But a design for 3 and 4 run against
copies of himself under the judge will show little, and should not then be read as "the design failed".

### 5.4 The design, if everything were built from nothing

The three roles stay exactly as rule 11 has them. What changes is what flows between them.

**The brain knows and forecasts, per row.** It reads the tables (items, the enemy, events) and keeps its own memory. Beside
its summary of the enemy it gives, for each row, a few forecasts learnt only from what then happened in the simulator:

- for an item row: his seconds and the enemy's seconds to it at its next spawn; who takes it next;
- for an enemy row: the enemy's stack and weapon; where he will be in 1, 2 and 4 seconds; and **the fight forecast: who dies
  first and the damage each way over the next 5 seconds if the fight is on now, one answer for each weapon he owns**. That
  last column is how rail and rocket use become a thing he can see the worth of without anyone dealing it to him;
- later, for a place row: whether the enemy passes it in the next few seconds.

These are the brain's ordinary lessons (truth only, rule 11), so they can be checked before anything acts on them, the way
`BOTS.md` idea 3 asks.

**The opponent is learnt in the brain, from the event list.** The game keeps what he perceived this game as rows: each
sighting (where, the enemy's weapon, which way he went), each pickup heard or seen (which item, how many seconds after it
spawned), each fight (where, the weapons, the damage each way, who left), each frag. The brain reads them by attention, so a
fight eight minutes ago is as reachable as one eight seconds ago and nothing has to survive in a GRU. The brain's lessons
stay the same forecasts as above. If opponents differ, those forecasts can only get better by using the events; that is the
whole mechanism, and it needs no new part. **No published agent has been shown to do this in a real-time game at any scale
near this one (section 5.2), so it is the least certain piece of this plan;** what is shown to work is the plain forecast of
the enemy's hidden state, which this design has either way. It is measured directly: the forecasts' error in a game's last third against its
first third, against an opponent with a habit. Across games (`BACKLOG.md` B-1) the same list is carried over for a known
player; that is an input at zero weight later.

**The head decides, by weight, over tables.** As decided: shares over rows, no dice, a learnt signal. Extended only by more
tables read the same way: places (the where), the enemy's forecast places (cutting off is "go where he will be", which is a
row, not a verb), and his own weapons (a row a weapon, so "have the rail up here" is the head weighing a row and the hands
free to follow). It reads each row with the brain's forecast columns on it. It names no intent: holding, denying and cutting
off are what a row of a certain kind plus its forecasts amount to.

**The hands act, reading the rows themselves** with the head's shares as their starting weight (section 4, point 1), and
choosing body, weapon key, aim and fire as one chain.

**The critic sees the truth, and who the opponent is.** A part a pay kind and a win part, as decided; given the opponent's
identity in the league once opponents differ, so that "this one always rushes" lowers the noise in the value and not only in
play.

**He tries ideas that last.** Once the above is in and opponents punish, if the readouts say he still does not find new ways
of playing: the head's signal gets a small random lean that changes slowly (it keeps most of itself for seconds) and whose
size the network learns. It is the aim's dice with a memory, at the head's speed. It is not a drawn target: nothing is
chosen from a list and nothing has to be held. **It does break the wording of W-022 ("the only dice are in the hands"), so it
is his call, and I would not open it before the stages that come first have been read.** The published two-speed shooter
agent is built this way; AlphaStar and OpenAI Five are not, and paid for it with scale and people's games, neither of which
this project has.

**Opponents.** Three kinds, all learnt networks, none a script: his own past selves (as now); **one that is trained only to
beat him** (a copy, paid frags and the result only, against the frozen current network, frozen into the league when it wins a
set share, then started again from his newest save); and **opponents with a habit, made by tilting their pay**, never his (one
paid extra for rail damage, one for the big items, one for damage dealt at a pickup). The research read
found that exploiters held to one strategy each keep their bite where free ones lose it. Rule 14 is about him; an opponent with
tilted pay is still a network that chose its play. These are what give rows 4 to 7 of section 5.1 a price.

### 5.5 What it costs here

| Piece | Cost |
|---|---|
| Per-row brain answers | The path is new network code in 3.1; each forecast needs a truth label per row from the game (`game/game_truth.py` grows). The fight forecast by weapon will be poorly learnt for weapons he hardly uses (rail in hand 0.32%) until the habit opponents exist: it learns from their fights too if the brain is trained on both seats |
| The event list | New game code: what is an event, what it holds, how many are kept (I would start at the last 64 with their ages). It was decided on 12-05 and has no design yet |
| Tables for places and weapons | Game code for each row's facts. For a place: what it sees of each big item and of the enemy's likely ways (the visibility set exists, `game/pvs.py`), its height, its ways out. No worth written by hand |
| The opponent trained to beat him | A second learner. The trainer peaks at 80 to 94 GB against a limit of 143 GB, so it runs in turns with the main run on the one card, not beside it. This is machine use and his to decide (rule 23) |
| Habit opponents | Each is a short run from his save with one pay weight changed, then frozen. Same machine cost in turns |
| The slow lean on the signal | Small: the draw function exists for the aim. The learner needs the lean stored a tick |
| The critic's opponent input | One input, zero weight at entry |

### 5.6 The stages

| Stage | What opens | Why here |
|---|---|---|
| **Before the build** | The four pages; the two measurements on 3.0d's end; the hand question; B-11 | Section 4 |
| **3.1, the meld** | The new shape with the six properties of section 5.7. The teacher's game and pay. The enemy table has one row; the brain's per-row answers are the teacher's brain lessons in the new shape plus the two columns already proposed (the enemy's seconds to each item, the fight forecast) | It changes the network, not the game (decided) |
| **3.2, the pay** | The judge deleted; the win pay is the result through the critic's win part; the item pay is the change in the stack difference (all decided 12-05) | Limit 2. No change of shape |
| **3.3, one unit** | The opponent trained to beat him and the habit opponents; the critic told who he plays; the event list's fight and pickup rows and the brain's forecasts read against them; the fight forecast by weapon | Limits 1 and 3 open together (rule 5): opponents without the forecasts give him nothing to read them with, forecasts without opponents give nothing to read |
| **3.4** | The place table and the enemy's forecast rows (the what and the where, decided 12-05); the weapon rows | Needs 3.3's opponents for a place to have a price (the 2.0b lesson in `DUEL_STRATEGY.md` 5.3) |
| **3.5, his call** | The slow lean on the head's signal | Limit 4. Only if 3.3 and 3.4's readouts show he does not find new play |
| **Later** | The event list carried across games for a known player (B-1) | Needs named opponents |

Each stage after 3.1 adds rows, columns, inputs or opponents. None changes a memory size, an output or who reads what, so
none is a meld.

### 5.7 What 3.1 must carry, because it cannot be added later

1. **Every list is a table of rows with a mask, of any length,** read through weights shared across the rows of a kind:
   items, the enemy (one row now), events. A new kind is a new table.
2. **The brain gives an answer for each row,** read by head and hands as columns of that row.
3. **The hands read the rows themselves,** the head's shares their starting weight.
4. **The body is one joint choice** (54 combinations), with aim and fire read after it. Three separate rolls cannot become
   one later without the hands relearning their outputs.
5. **The event list is read by attention by brain and head,** so that memory does not depend on the 9.6-second learning
   window.
6. **The brain and the critic are their own networks;** the memory sizes (512, 1024, 512); layer normalisation.

Addable later at zero weight, so not needed in 3.1: more forecast columns; more tables; the critic's opponent input; a wider
signal; the slow lean; the cross-game list.

### 5.8 Read from 3.1 on, so that strategy is judged by his own numbers

- The head's share on the enemy by state (ahead, level, behind), and what the hands look at when the head's top row is an
  item and the enemy is in view.
- Each brain forecast's error, per row kind, and in a game's last third against its first.
- Fights begun ahead against behind; frags within 10 seconds of a fight he began.
- Damage dealt within 2 seconds of an enemy pickup of a big item.
- Frags and damage by weapon **by range band**; the rail's time in hand above lightning range.
- From 3.3: the record against the opponent trained to beat him, and how many updates each new one needs to reach its share.

### 5.9 What would show this plan wrong

- After 3.3 the forecasts are good (low error) and his play does not change: then the head has what it needs and does not act
  on it, which points at limit 4, or at the pay.
- The forecasts' error is no lower late in a game than early, against a habit opponent: the event list is not being used;
  look at what an event holds before adding anything.
- The opponent trained to beat him wins by something the simulator allows and the game does not: useful, but it is a hole to
  close and not a strategy to answer.
- With the hands reading the rows themselves, the head's shares go flat and the hands do all the choosing: the head has
  become a passenger. W-022 already names flat shares as its own wrong-if; this change makes it more likely, and the pull on
  the shares during the meld is what guards the start.
- He chooses more fights and wins fewer games: the pay is paying for the look of strategy (`STRATEGY_PLAN.md`).

## 6. The forks that are his

1. The hands read the rows themselves with the shares as starting weight, or get the pre-mix as decided on 12-06 (section 4,
   point 1). I recommend the first. It changes a decided line of `MELD.md` 7.2.
2. The brain answers per row from 3.1 on (point 3). I recommend yes.
3. The hand: looked at before the meld's card, or carried into it with a wrong-if line (point 5). I recommend before.
4. The two measurements on 3.0d's end: a go or not (point 4).
5. 3.3 as one unit of opponents and forecasts, and the machine time a second learner takes (section 5.6).
6. Opponents with tilted pay: allowed under rule 14 or not (section 5.4).
7. The slow lean on the head's signal: ever, given W-022 (section 5.4). I recommend not deciding it now.
