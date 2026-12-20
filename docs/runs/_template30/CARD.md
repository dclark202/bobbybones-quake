# <run>: <one line: what it is>

| | |
|---|---|
| **Kind** | main \| side |
| **Status** | draft \| decided \| running \| done \| dropped |
| **Question** | The one thing this run answers |
| **Start** | The save it starts from |
| **Against** | The control, and who he trains against |
| **Length** | Updates, and how long that takes |
| **If it works** | Main: its end becomes the next start. Side: what it gives the main line (an opponent, a proven input, an answer) |
| **Records** | The `WORKLOG.csv` rows |

## The aim

In the owner's words, quoted, with the date. Then in one line: what he would do in a game that he does not do now.

## What was tried before

Every entry of `docs/HISTORY.md` this card touches. An idea marked dropped is here only with what is different this time.

| Idea | Its entry says | Here |
|---|---|---|

What the research says (`docs/research/`, or a new read): who did this before, and what it changed for them.

## The changes

Every change in full, so that this card alone tells what the run was. For each: what it is, a moment in a game where it matters, why it should
work, and whether it is in the code, only needs setting, or must be built. What he is paid for, his inputs, his lessons, his opponents.

## Settings that must be on

`tools/sync/drift.py --card <run>` compares this table with the run's files. A fix that is in the code but off is the commonest fault here.
Where: `run` (run.toml or the trainer's file), `game` (settings/game.toml), `start` (the start save's own block).

| Setting | Value | Where | What it turns on |
|---|---|---|---|

## Hand-set or assumed

| What | Why this value | What would show it wrong |
|---|---|---|

## Weaknesses, unasked

## What it should show

By which check, against which number of the control or of an earlier run. A mark is one shown to be reachable.

## What the monitoring session reads

One line for each hope, fear and hand-set value: what to look at, its readout paths in backticks, what is expected and by when; or
"no number: cannot be read" (`docs/runs/README.md`).

## Before the start

The replays in `tools.toml`, the dry run, two updates at full size, the check at update 0.

## Decisions

The owner's words, dated, newest last. The sections above are rewritten to match; this list keeps how it got there.

## Result

Written by `review-run` when the run ends; nothing above it changes after that.

- **Verdict** (the owner's):
- **Checks:** update, record, win rate, frag share
- **Against the card:** each line of "What it should show" and "Hand-set or assumed": met, not met, not readable, with the number
- **Where it stopped improving:**
- **The assumption that failed, if it did:**
- **What it leaves:** saves, and the entries of `docs/HISTORY.md` written or changed
