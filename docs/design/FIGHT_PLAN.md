# He must fight: the fault, what to do now, what to do after the meld

**Status: proposed 2026-12-07, not decided.** Asked for by the owner (`WORKLOG.csv` W-049, his words there). Nothing is built.
Section 4 (now) is written out as 3.0d's card: `docs/runs/3.0d/CARD.md` with its `DETAILS.md`, `EVIDENCE.md` and `REVIEW.md`;
where they differ, the card wins. This page keeps the fault as a whole and the plan after the meld.

Read for this page: 3.0c's last training row (`data/sim_runs/duel_gru_3_0c/metrics.jsonl`, update 145, first repository); the
carried game on branch `carry` at `01790e2` (`game/game_targets.py` 932-960 and 1008, `game/win_judge.py`'s head, `game/game_hand.py`,
`game/inputs_declared.py`); the first repository's trainer (`sim/train_duel_rnn.py` 3481-3506, 3577-3590, 9078); `docs/design/
STRATEGY_PLAN.md` and `MELD.md`. The movement network's path was read by a worker (W-047) and its deciding lines checked here.
Not read: the fight options' code, the item picker's training, the pay's code line by line (the pay's sizes are the trainer's own
books).

## 1. What he does today, in his own numbers (3.0c's end, training games)

| | |
|---|---|
| His target is "the enemy" | 3.6% of the time. Items 83.7%, the pros' holding places 12.4% |
| With the enemy seen in the last 2 seconds, of his changes of target | 5.7% go to "the enemy" (4,108 of 71,862) |
| When he is ahead on stack, he is headed for the enemy | 4.9% of readings (level 2.7%, behind 1.6%) |
| Where "the enemy" leads | To the item or holding place nearest the enemy's believed place, not to him |
| Trips | 75.5 a player-minute; 9.4% reached, 87.3% abandoned |
| The enemy in his view | 19.7% of the time |
| Frags | 2.57 a match-minute, 83% with the lightning gun |
| The pay, by size | The win judge 42%; damage, frags and deaths 43%; items 14% (of which the pay for taking big items in order 2.4%) |
| The scores that decide his target | The item scores' size 19.5; the fight lever on "the enemy" 0.45 |

So he fights often, but almost never by choice: two item walkers meet. Even ahead on stack, with the enemy just seen, he goes for
him one time in twenty.

## 2. The fault

**Everything his body can be told to do is "walk to a place on a list", and the enemy is not on that list in any real sense.**
Four parts hold that in place:

1. **The list is places.** 16 of his 17 targets are items and the pros' spots. The seventeenth, "the enemy", walks him to an item.
   Choosing it is useless, so he does not.
2. **A route-walker pushes his keys and his mouse all the time,** in sight of the enemy too (W-047): toward the place, while he is
   trying to fight. The fight options add more places (points taken from the pros' games).
3. **Body, aim and fire are three separate rolls,** and he is told nothing about what his body does to his aim.
4. **The part that chooses his target is not paid for fights** (N6): its pay is items and the judge only. And **the pay's
   largest part is a judge of stack and weapons** (`game/win_judge.py`: his chance of winning from the frag lead and
   the stack edge). It pays the moment an item is taken, fight or no fight. The pay is not mainly item pay (items 14%, combat 43%),
   so the pay is not the first fault; the means are. But the judge rewards collecting on its own.

And one thing outside him: **in self-play two collectors never punish each other.** Each takes his items, they trade when they
meet, and nothing in his opponents makes item-running lose.

The meld as planned removes parts of this (no movement network, no holding places, one head, the enemy row with a real route).
Melded from 3.0c it would still copy a collector's choices, and the planned pull leaves his movement on the enemy row untaught
because the teacher's is wrong there. A teacher that fights is worth more than a note not to copy one that does not.

## 3. The rules proposed for every design from here

- **R1. Only his own network moves him, always** (owner 12-07, W-055: "ABSOLUTELY NOTHING should take over movement, period").
  Nothing beside it adds to his keys, mouse or fire, in a fight or out of one. Ways reach him as inputs only.
- **R2. The enemy is a real destination and a real object of his inputs,** always. No place stands in for him.
- **R3. Body, aim and fire are one choice,** made by the network's own outputs.
- **R4. Items are worth what they do for fights and wins.** After the meld nothing pays for a pickup as such.

## 4. Now: 3.0d, in the existing network

Beside the fixes of W-046 and the aim's dice (`docs/runs/3.0d/DETAILS.md` 1).

**N1. "The enemy" leads to the enemy.** The target's way goes to where the brain believes he is (his seen place while seen). The
game gets ways between any two points of a map (today it only has ways to items and holding places); 3.1's enemy row needs the
same and takes it from here. The fight options' points and the pros' spots no longer stand in for his place.

**ON HOLD (owner 12-07, W-056): this was a misreading of his words. He forbids a hard override of movement; he did not ask for the movement network's adds to be removed. Not decided; do not build from it.** **N2. The movement network adds nothing, anywhere** (R1; decided W-055). Its three adds go from full at update 0 to nothing at
update 25 on every frame, and the part is then gone. He walks by his own keys from his ways' inputs.

**N3. Body, then aim, then fire: one choice in the hands' own output layer.** Not a part beside it and no cost on its size.
- **Body:** one output over the 27 combinations of forward/back, left/right and jump/crouch (walk stays its own key). It starts
  with exactly the odds the three separate keys give today.
- **Aim:** the layer that makes the turn's 61 and the pitch's 35 scores also reads the body that will play (after the fingers'
  holds, by the game's own rule). The new weights start at zero.
- **Fire:** the fire score also reads the body and the turn and pitch steps just drawn. New weights at zero.
- Update 0 plays exactly as 3.0c's end. After that these are the hands' own weights, learnt at the hands' own rate.

**N4. Inputs that tie body to aim** (7, all at zero weight at the start; definitions and scales in `docs/runs/3.0d/DETAILS.md` 3):
the enemy's slide across his view, left-right and up-down, each split into the enemy's part and his own part (4); his sideways
and closing speed against the line to the enemy (2); the time until he lands (1). Four more for "what each key would do" were
cut after the review.

**N5. The pros' eight holding places leave his target list** (12.4% of his time; rule 13; the meld drops them anyway). The teacher
then spends its time only on rows the student has.

**N6. The part that chooses his target is paid for fights.** Found by the second agent's review and checked in code
(`docs/runs/3.0d/EVIDENCE.md` 7): the item picker owns all of the learning of his target's scores, and its pay is the item pay
plus the judge's win pay. Damage, frags and deaths never reach it directly. In 3.0d its pay is his whole pay. This is the
largest single cause of section 2's fault and was missing from this page's first draft. The pay itself stays 3.0c's; the judge
stays through 3.1 as decided.

**Read at every check, both seats:** the share of time his target is the enemy, in all, in contact and when ahead (today 3.6%,
5.7% of changes, 4.9%); frags within 10 seconds of a contact that began with the enemy as his target; fights begun ahead against
behind; in contact, the share of time he moves sideways with the enemy and how the whole slide compares with the enemy's part;
the movement network's add in contact (to zero by update 25); the record.

**Shown wrong at update 40:** his share on the enemy when ahead has not at least doubled; or his record against 2.2e's end falls
under 60% while it does.

**Weaknesses, unasked.**
- His score for "the enemy" starts far below the item scores (0.45 against 19.5). N1 makes it worth choosing; only pay can raise
  it, and a short run may not get far. Nothing here forces it (rule 14).
- N2 and N5 change his play from the first updates; the first checks will dip.
- 3.0d now carries the new trainer, the fixes, the dice, N1 to N6. The readouts tell them apart; the record does not.
- Still a sum of parts trained apart for where to go. That ends at the meld, not here.

## 5. After the meld

**The hands (for the hands' page).** One network, 512, 40 times a second, nothing bolted to it. One choice a frame: the body as
one output over every key combination, then turn and pitch read with that body, then fire read with both; the aim through dice
with a lean. The slide inputs and the what-each-key-would-do inputs from the first update. Ways reach him only as inputs (the next
step and the seconds, per row), never as a push on his keys.

**The pull.** With 3.0d's end as teacher, the teacher's movement in a fight is its own, so the student's movement keys are pulled
on the enemy row too (`MELD.md` 3.4 says "no" today because 3.0c's teacher walks to an item there).

**The head.** The rows as decided, with two additions so that items are read as means and fights as the point:
- every item row also holds the enemy's seconds to it and whether the way there crosses the enemy's line of fire;
- the enemy row holds the brain's forecast of a fight started now (a new brain output trained on what happened: who died first,
  the share of damage over the next 5 seconds). This is how he sees an uneven fight (rule 16) without a judge written by hand.

**The pay.** When the judge goes (decided: the run after 3.1): frags, damage, the game's result. Decided on 12-05 for that run:
"the item pay is the change in the stack difference". Proposed instead, by R4: that item pay starts there and fades to zero on the
clock within that run; the critic, which sees the truth, carries what a stack is worth.

**Opponents.** The league of each generation's best and opponents trained to beat him (`STRATEGY_PLAN.md` step 2, row 2, open)
come first after the pay: they are what makes item-running lose.

**Read from then on:** the head's share on the enemy row by state (ahead, level, behind); frags a minute from fights he began;
fights begun ahead against behind; the weaker side hitting first (3.0c 0.33, the pros 0.47); out-stacked, he dies (0.42; the pros
0.30).

## 6. What would show this plan wrong

- After 3.0d he chooses the enemy more and loses more: the fight itself (aim, movement) is the limit, not the choosing.
- After 3.0d his share on the enemy does not move: the choosing cannot be learnt in the old sum of parts in a short run; the meld
  then carries it, and the teacher is still a collector on that row.
- After the meld and the pay he still collects: the opponents do not punish it yet.
