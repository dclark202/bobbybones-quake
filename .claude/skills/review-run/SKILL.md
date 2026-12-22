---
name: review-run
description: Review a training run that has ended, or a stretch of one the owner asks about - the verdict against its card, where it stopped improving, which assumption failed, what next - and write it into the card, the history and the principles. Use when a run ends, or when the owner asks how a run went or what to do after it.
---

# Review a run

The mechanical close (helpers stopped, saves listed) is the skill `run`'s. This one is the reading. The owner gives the verdict; you bring the
numbers, what they mean and a recommendation.

## 1. Read

1. The run's card whole, above all "What it should show" and "Hand-set or assumed".
2. Its checks: `python tools/run/readout.py --run <run> --checks`. Its numbers: `--key`, `--path <p> --check-series`, `--paths` to find one. Never
   work a number out another way. A number from a new probe that surprises is first a question about the probe.
3. `docs/HISTORY.md`: every earlier attempt at the same aim.
4. The code path of any part you will blame or credit.

**A review reads what the run already recorded. It plays nothing new.** No test game, probe or measurement without the owner's word, however short
and even with the machine idle (the owner, 12-22: "Running those test games without me asking was not correct"). Where the records do not answer a
question, write "cannot be read", then ask him: what would be played, how long, and what the answer would change.

## 2. Answer, in this order

1. **Did it do what the card asked?** Each line of the card: met, not met, or cannot be read, with its number.
2. **Where did it stop improving?** The update, and what moved just before it.
3. **Why?** A cause is shown by the network's own numbers (its scores, shares of frames), or it is called a guess. Changes that ran together and
   were not split are said to be "not split".
4. **Which assumption failed,** and which earlier attempts share it?
5. **What next?** One recommendation, then its cost. For a side run: what the main line takes from it, and what it does not.

Read a 200-game check as good to about 7 points either way, a single map to about 10, and say when a difference is inside that. Compare with
the people's measured limits whenever aim got better: a hit rate no person has is a fault, not a success.

## 3. Write it down, unasked

1. The card's **Result** section, and its Status. Nothing above Result changes any more. (Older cards without one: `RESULT.md` beside them.)
2. `docs/HISTORY.md`: the run's row, and every idea's entry it touched: what happened, and In use, Open or Dropped.
3. `docs/design/PRINCIPLES.md`: a point the run proved or broke is moved or struck out. A new point needs the owner's word.
4. The `WORKLOG.csv` row, with `tools/sync/worklog.py` (skill `sync`): two or three sentences and the card's path.
5. Then the full pass of the skill `sync`, before the next card is written.

After the owner plays him, his words go into the Result too: fun, weapons, aim, whether he avoids fights he should. His play tests have shown
faults the win rate did not.

## Keeping this skill true

When the owner corrects something this skill covers, edit it in the same turn and replace the old text.

Describes: docs/runs/_template30/CARD.md, tools/run/readout.py
Checked: 2026-12-22 16:55
