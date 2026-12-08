# 3.0d: for the reviewer

The owner is cross-checking this card with a second agent. This page says where the design session is least sure, so the review
can go there first. A finding is most useful as: the claim, the code or number that contradicts it, and what to do instead.

The ground rules are `CLAUDE.md` (rules 1, 5, 12 to 16 matter most here). The aim of the bot is to win duels by fighting well;
items matter only as they win fights (owner, 12-07, `WORKLOG.csv` W-049).

## The claims most worth attacking

1. **"He does not choose the enemy because the choice is useless and his legs are not his in a fight."** The numbers are his
   (`EVIDENCE.md` 1); the cause is an inference. Other causes that fit the same numbers: the pay makes hunting not worth it even
   with a real way; the kept random numbers and the item scores' size (19.5 against 0.45) fix his target whatever it is worth.
   Check: what a frag, a death and a big pickup pay (the pay's code), and how the target's scores are trained.
2. **A1's cost.** Ways between any two standing points of a map. Check how many standing points a map has and what the carried
   game's route tables hold; whether a cheaper exact form exists (a single search from the enemy's point when it changes).
3. **A2's switch.** Contact as "seen in the last 2 seconds". Is that the right edge for "in a fight"? What does the old network's
   memory do when the movement network's add into its input (`legs_door`, size 8.7) goes to zero in contact and comes back out of
   it: does the jump at the edge hurt more than the push did?
4. **B: body, aim, fire in order.** Is the order right (fire after aim, or fire before aim)? Is 27 combinations one output the
   right body, or should walk be in it? Does 3.0c's "a locked finger records no choice" still give the learner the right odds
   over the 27? Does reading "the body that will play" leak anything a person would not know (it is his own hand)?
5. **D: the dice.** The model says a lean does not smooth anything by itself and makes aim worse at today's spread; the bet is
   that this cost teaches narrow odds. Attack the bet: could he instead learn to wobble his odds to cancel the lean, or give up
   the lightning gun as 3.0b did? Is the hand's lag (127 ms) the right memory, or should it be the time for a deviation to come
   back through his eyes (his reaction time, 100 ms, on top)? Is crediting each step as a fresh draw sound enough for this
   learner (`unify.first_err`, the item picker's kept numbers in W-021)?
6. **C3: "what each key would do".** These are small forecasts from the game's own movement rules. Are they worth their cost, or
   can the network work them out from inputs 2, 5 and the keys held?
7. **A3 and F in this run.** Taking the holding places and the order pay out now changes his play at update 0 on top of
   everything else. Is that worth a cleaner teacher, or should they wait for the meld?
8. **Too much at once.** The card lists it as a weakness and relies on readouts to tell the changes apart. Is there a change here
   that should be its own run, given that the owner wants the fault treated as one and the run kept short to medium?
9. **What 3.0d cannot do.** The chooser is still a sum of parts trained apart with a kept draw; the judge still pays stack at
   pickup; self-play between collectors does not punish collecting. Is anything in `../../design/FIGHT_PLAN.md` section 5 (after
   the meld) needed before the meld for the teacher to be worth copying?

## Not read by the design session (a review that reads these is worth more than one that re-reads the rest)

- The fight options: first repository `sim/duel_env.py` 694-708, `_cmb_points` 9790-9816, `_bel_src` 6710-6724; the fight network
  and its lever. A1 says their points no longer stand in for the enemy's place; what else they do is unknown here.
- The pay: carry `game/game_pay.py` and the reward's assembly in the trainer; the term `big_order`.
- The item picker and the slow plan: how their scores are trained and why they are 40 times the fight lever's size.
- `limit_keys` in full (carry `game/game_keys.py`), with `JUMP_EVERY`'s jump read between the hand's readings: B's "the body that
  will play" has to be exact there.
- The trainer's output layer and how the stored choices are scored (first repository `sim/train_duel_rnn.py` around 3420-3562 and
  11340-11500), for B's build.

## How to check the numbers

- `EVIDENCE.md` gives the field of 3.0c's last training row for each number: `tail -1 data/sim_runs/duel_gru_3_0c/metrics.jsonl`
  in the first repository.
- The dice's table: `python docs/runs/3.0d/dice_model.py`.
- The checks' numbers: `data/sim_runs/duel_gru_3_0c/watch/watch.log` in the first repository, lines with "check update 145".

## What the owner has said, in his words

`WORKLOG.csv` rows W-046 (the fixes; 3.0d's end as teacher), W-048 (movement and aim together), W-049 (he must fight; the
movement network; "the enemy" must lead to the enemy), W-043 (an aim change is a retrain, never a reason to delay the meld).
