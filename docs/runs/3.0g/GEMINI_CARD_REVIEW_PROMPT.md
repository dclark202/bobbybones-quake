# Review of 3.0g's card

## Context

Run 3.0f was a pilot that taught the hands with labels worked out by replaying the recorded fight with one thing swapped. It
was stopped at update 38 and lost 13-187 to 3.0d's end. You reviewed its code (`docs/runs/3.0f/GEMINI_CODE_REVIEW.md`) and
its open decisions (`docs/runs/3.0f/GEMINI_DECISIONS.md`). The owner and the design session then went through them
(`WORKLOG.csv` W-184, every decision in the owner's words) and changed the design: a choice is no longer scored by replay. The
game is copied at a sampled moment, one choice is given for one frame, both networks play on, and he learns from that play.

The new card is `docs/runs/3.0g/CARD.md`. It is being built while you review. Your job is to test the card, not to accept it.

Read first: `CLAUDE.md` (rules 1, 5, 7, 14, 16, 33), `docs/design/PRINCIPLES.md`, the card, `WORKLOG.csv` rows W-162, W-168,
W-181 to W-187, and `docs/runs/3.0f/measure/fight_or_leave.md`.

## Decided by the owner (do not reopen; test how they are built, not whether)

1. Weapon, click fire and strafing are taught by copies of the game played on; the copies' frames are training play.
2. A given choice lasts one frame. No hold of any length on any choice of his.
3. Only lightning, rail and rockets are ever given as a weapon.
4. The real match is the only thing that continues; the best copy is never kept as the game.
5. The replay labels for weapon, fire, dodge and freelook are deleted; the held trigger has no label.
6. The aim label stays for the instant weapons only; rockets and plasma are out of it.
7. The price is an input only; nothing shifts the item picker with it.
8. All of it opens together.

## The questions

For each: the evidence with file and line or the record's key; your verdict; what is missing and could only come from a
measurement (name it, do not run it).

### 1. Is the card what was decided?

Compare the card, line by line, with W-184's "decided / next" (items a to s; later items replace earlier ones where it says
so). List every place the card says more, less or something else.

### 2. Does anything in the card still score a choice without playing it out?

The owner's rule: "Anything we're paying this way has to be able to 'let the game play out' with the choices made, learn from
them, and pay accordingly." Check each part that teaches: the three kinds of copy, the credit term (card section 2), the
every-frame part's lesson (section 3), the aim label (section 4). The card claims the aim label for instant weapons is exact
because the shot leaves 50 ms after the step and the enemy sees him 100 ms late. Check that claim in `game/cf_aim.py` and
`game/game_inputs.py`: is there any way the enemy's place at the shot depends on his mouse move within those frames
(knockback from an earlier tick, his own body's move, the two frames with no command)?

### 3. The credit term (card section 2)

- Is "each played option's chance moves by its chance times (its value less the average under his own chances)" an unbiased
  estimate of the gradient of his expected pay with respect to that output's scores at that state? Say what it assumes.
- The options' chances are renormalised over the options played (a weapon key has ten values; only up to three are played).
  What does that do to the options not played, and is it right?
- An unowned weapon's copy is left out of the term. Is anything lost or biased by that?
- The usual pay's own term on that output is left out on the moment's frame. Is that right, or is credit lost or counted
  twice anywhere (the real match's later frames, the value output's lesson, the joint ratio across outputs)?
- The value at a copy's end is his own value output, which reads only what he senses and was trained on play where he
  chose his own weapon. Is it biased for a state he reached holding a weapon he rarely holds? What would correct it?

### 4. Noise: what W-162 says about each kind

W-162 measured a two-second forced target, 4 to 6 s of play, four sets of common dice: signal against noise 0.34 to 0.39.
- From that and from the published work on branching a simulator with common random numbers (the card cites the "vine"
  procedure of the TRPO paper from memory: check the citation and what the paper and later work say about its variance),
  how many moments an update does each kind need for its term's direction to be trusted? Give the arithmetic.
- For strafe (one frame given, 1 s played) and click fire (one frame, 1.5 s): is there a way to make the choice weigh more
  without holding him to it and without a formula? The owner has ruled out any hold.
- The card measures "how far copies of different options differ against repeat copies of one option" in a small run. Is
  that the right measurement and what pass mark follows from the data, not from a hand-set number?

### 5. The same dice

The copies run as spare matches inside a worker's batched game, whose random streams are shared across matches
(`game/game_setup_arena.py:71-85` and the other streams; the seats' action draws in the trainer). The card says a copy draws
the same numbers as its source match frame by frame. Find every stream a match's play reads (game, senses, hand, brain,
both seats' action draws, the league opponent's) and say which can be made common per match and which cannot. If the two
matches' draws come apart in count once their play differs (one fires, the other does not), does "the same dice" still mean
anything, and what should it mean?

### 6. The copy being exact

`tests/branch/` holds the exact copy used by W-162 (a deep copy of a one-match game, the engine's player state found in
memory, Windows only). The build copies one match's rows inside a batched game instead, with the engine's
`qsim_save_one` / `qsim_load_one` (`game/qsim.py`). List what a match's state consists of (the game's arrays by seat and by
match, the engine's player state and its frame copies, shells in flight, items and timers, the senses' and the hand's kept
state, the brain's kept state, the seat runner's, both networks' memories, fingers and holds) and name what is most likely
to be missed. Is `playerState_t` alone the engine's whole state for a player?

### 7. The old weapon scores' fade

3.0f's card fades the old weapon scores to zero over updates 0 to 25 while the chooser learns. That was decided when a strong
label drove the chooser. With the copies' weaker and noisier term, does the fade still stand, or should the old scores stay
and learn beside the chooser until a later run? Show what in the pilot's numbers bears on it (the weapon key's share kept, the
chooser's scale, updates 5 to 7).

### 8. Shares and lengths

One third of a worker's matches as copy slots; of the copy frames, weapon one half, click fire and strafe one quarter each;
3.0 s, 1.5 s, 1.0 s. From 3.0d's records (how often each kind of moment occurs, how long fights last, how often he owns two
or three of the main weapons): will the slots fill? Which hand-set value is most likely wrong, and what would you set?

### 9. What will go wrong

Name the three most likely ways this run fails, each with the number that would show it by the check at update 5 or 10.
Say whether the card's readouts already catch each.

### 10. The aim label's bounds

With one direct shift left (the aim label on turn and pitch): are the falling multiplier, the per-output budget, the cap on
memory and the decay all still needed, or do some now do nothing? Check your own figures from the decisions report against
`data/runs/duel_gru_3_0f/metrics.jsonl` records 145 to 244 for 3.0d's turn and pitch moves.

## Rules

- Write the report to `docs/runs/3.0g/GEMINI_CARD_REVIEW.md`, one section per question, each ending in a verdict line.
- Read the code path itself before a claim. Give the numbers a claim rests on, with file and line or the record's key.
- You may write small scripts that read `metrics.jsonl`, the checks' files and the settings and do arithmetic. Do not run
  the simulator, training, servers or anything on the GPU. Do not touch a run folder. Edit no file but the report.
- The repository is on Linux now: paths are relative to the repository's root.
- Where the evidence does not settle a question, say so and name the smallest measurement that would.
- Plain words. No coined name without saying what the thing does. No odds. A frame without a shot is "does not fire", never
  "hold".
