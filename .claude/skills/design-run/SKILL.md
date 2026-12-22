---
name: design-run
description: Design a training run with the owner and write its card - a main-line run or a side run (an exploiter, a specialist, a test). Use whenever a next run, a change to how he is trained, paid or informed, or "what should we try" is discussed. It reads the history first and ends with a card ready to build; it never starts a run.
---

# Design a run

A run is an experiment: one question, a card that holds the whole design, a result written on the same card. Do not edit the card or any
page until the owner says a point is decided.

## 1. Before saying anything

Read, in this order, and keep the entries you use:

1. `docs/HISTORY.md` whole: the runs, and every idea near this one. Before calling an idea new, search the first repository's page too:
   `git show legacy-final:docs/HISTORY.md | grep -i <word>`.
2. The last run's card, its Result, and the cards of every run whose entry you will cite.
3. `docs/design/PRINCIPLES.md` (the form every new part takes) and `STATE.md`.
4. The code path of every part you will describe. Never describe a part from a comment, a page or memory.

A dropped idea comes back only with what is different this time. When the same aim has failed more than once, name the assumption those
attempts share and remove it; do not offer a variant.

## 2. Main or side

| | Main run | Side run (an exploiter, a specialist, a test) |
|---|---|---|
| For | The next best network; its end can be the next start | One question, or an opponent for the main line |
| Trains against | Himself and the league | One frozen save, named, under its own saved settings |
| Judged by | Wins against the control, and the aim of its line (3.1: the three aims on `docs/runs/3.1a/CARD.md`) | Whether he plays differently and holds his own; then the win rate |
| Afterwards | Promoted or not, on the owner's word | Never promoted by itself. Its card says what it hands the main line: an opponent, a proven input or lesson, an answer |
| Name | `3.1a`, `3.1b` ... | `ex_<line>_<n>` for an exploiter |

Rules for every side run (the owner's):
- He plays fair: no extra ammo, nothing dealt at spawn, human senses and hand. No ban on a weapon: it makes him worse at everything.
- Different behaviour first, a fair fighter second. He need not start exactly as the main line plays: a wrong input is corrected, never kept.
- Steer by what is paid and what he is told, and give it time: ex_3.0_2 fell to 17.5% at update 160 and ended at 58.5%.
- ex_3.0_1 (the lightning ban) is evidence about bans, not about rockets.

A side run starts when the main line needs an answer or an opponent, and its card names the main run that waits for it.

## 3. Discuss

- First the design that is right if everything were built from nothing; then what it costs here. The cost never changes the pick.
- Be critical. State a doubt once, with numbers, then design for the owner's aim.
- Every question and recommendation goes by the skill `ask-owner`.
- Changes that only work together open together, at a size meant to change how he plays. Never one at a time in small steps.
- After several rounds on one part, converge: the simplest design that meets what he asked for, and what would show it wrong.
- Judge every design first by: does this make him fight, and win fights? Items matter only as they win fights.
- Look for what the simulator can score for choices he did not make (`PRINCIPLES.md` 7); the owner wants it used more.
- Never take weapons away to teach one: switching weapons inside a fight is part of good play.
- A lesson or pay that values weapons is shown with what it gives each of rockets, rail and lightning by range before a go: if lightning wins
  everywhere, say so and say what it misses.
- Judge rockets by damage a rocket, never by rate of fire: a rocket fired the moment it is ready is easy to read.
- Say "does not fire", never "hold", for a frame without a shot. Never propose a timed hold, a lock or a drill.
- Ask of every weapon: what is this weapon's own aim question, and does his input answer it? Good players own rockets, rail and lightning
  most of the time: report owning and using apart.

## 4. Write the card

Copy `docs/runs/_template30/CARD.md` to `docs/runs/<run>/CARD.md` and fill every section. The whole design goes on it: someone who reads only
the card knows what the run was. In particular:

- **What was tried before**: every history entry it touches.
- **Settings that must be on**: every fix and part that is in the code but off by default, with its value and where it is set. Check each in
  the code. Fixes left off without anyone noticing are the commonest fault here.
- **Hand-set or assumed** and **Weaknesses, unasked**: what would show each wrong, with a number.
- **Checks**: 200 games every 20 updates against the control, 100 at 5 and 10. A run that changes the game is also compared in the start's own
  game, and with each seat under its own hand.
- Each new input goes through the skill `add-input`.

Add the run's row to `docs/HISTORY.md` (verdict "not started"), and each new idea as Open. Record the decision (skill `sync`, small pass).
A card that changes much can go to an outside review (skill `outside-review`) before the build; offer it, the owner decides.

## 5. Build and hand over

"Build it" covers everything up to ready to start: the code, the tests, the start save, `run.toml`, `tools.toml`, then the skill `run`.
A build goes on `main`, with no branch or worktree (skill `sync`, Branches and worktrees). While a run trains from this folder, code it reads
waits until it ends; a build that cannot wait goes on a branch only on the owner's word, merged before the pre-start and deleted.
Work goes to an `opus-worker` with a full brief: the card, the files, what is decided, what must not be touched, the tests that prove it, and
what to report. When a goal needs a part or a stage the plan lacks, add it and say so in a line; do not hand the gap back. Build so that small
changes (shares, lengths, bounds, which weapons a lesson judges) are settings, not rebuilds.

Tests: each names the decision it feeds; a test whose result would change nothing is not run. Carried or changed code is accepted by running it
(tests, a dry run, a short run at full size with sane numbers), not by proving it equal to the old to the bit; every difference in behaviour is
listed to the owner. No proofs for networks no run still uses. Where the build does less than the card, that is a `DEVIATIONS.md` row and a question to the owner at the time.

## Keeping this skill true

When the owner corrects something this skill covers, edit it in the same turn and replace the old text. The same mistake a second time
becomes a check in `tools/sync/drift.py` or a test.

Describes: docs/runs/_template30/CARD.md, docs/design/PRINCIPLES.md
Checked: 2026-12-22 16:55
