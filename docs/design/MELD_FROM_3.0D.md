# What 3.0d changes for the meld (3.1)

Written 2026-12-07 by the 3.0d design session for the 3.1 meld discussion session, on the owner's word ("Make sure the 3.1 meld
discussion session has the updated info, I will continue the discussion for the movement + aim network there"). It lists what
was **decided** for 3.0d, what each decision does to `MELD.md`, and what is only **proposed** for the new network. It changes
nothing in `MELD.md` itself: that page is the meld session's. Sources: `docs/runs/3.0d/CARD.md` (its last section wins),
`DETAILS.md`, `EVIDENCE.md`, `GEMINI_REVIEW.md`; `docs/design/FIGHT_PLAN.md`; `WORKLOG.csv` W-046, W-048, W-049, W-051, W-052.

## 1. The owner's ground for all of it (W-049, his words there)

The point of the game is to fight; items matter only as they win fights. He does not fight by choice today: 3.0c's end has "the
enemy" as its target 3.6% of the time, and that target walks him to an item. Nothing may steer him to items or take a fight from
him. Movement, aim and fire are one choice inside the network, jump and crouch included. A meld from a collector gives a collector.

## 2. Decided, and what it does to the meld's page

| Decided for 3.0d | What it means for `MELD.md` |
|---|---|
| **3.0d's end is the teacher**, not 3.0c's (W-046). 100 updates or 12 hours from 3.0c's end, in this repository, on the carried trainer (W-045) | Every "3.0c's end" as teacher reads "3.0d's end". The teacher's game is 3.0c's plus the rows below |
| **"The enemy" leads to the enemy's believed place** (his seen place while seen), over ways between any two standing points made from the full route graph | The student's enemy row and the teacher's target now mean the same thing and read the same table. 3.4's note that the teacher walks to the item nearest him no longer holds |
| **The hunt does not end when the enemy comes into view** (today sight marks it done and redraws the target) | The teacher's target odds in a fight are no longer a fresh draw at first sight |
| **ON HOLD (owner 12-07, W-056): this was a misreading of his words. He forbids a hard override of movement; he did not ask for the movement network's adds to be removed. Not decided; do not build from it.** **The movement network adds nothing, anywhere** (owner 12-07, W-055: "ABSOLUTELY NOTHING should take over movement, period"): its three adds fade to zero over updates 0 to 25 on every frame and the part is gone from 3.0d's end | The teacher walks and fights by its own keys, as the student must: there is no movement branch to shadow or to explain away. 3.4's "movement keys: no" on the enemy row rested on the teacher's legs not being its own; whether they are now pulled is the meld session's call (proposed: yes) |
| **The pros' eight holding places are out of his targets** | The teacher's 9 targets (none, mega, red armor, rocket, rail, lightning, two yellow armors, the enemy) are all rows the student has; none of the teacher's target odds is unteachable |
| **The item picker is paid his whole pay, fights included** (it owns all the learning of the target's scores and was paid items plus the judge only) | The teacher's target odds are learnt from fight pay for the first time. How far they move in 100 updates is not known; the slow plan's pull (2 x log of its own forecast) holds them back and is only watched |
| **Body, then aim, then fire, as one choice in the hands' output** (W-048, W-049): one body output over the 27 combinations of forward/back, strafe and jump/crouch; the aim's scores read the body that will play; fire reads the body and the steps drawn | 3.3's table changes: forward, strafe and jump/crouch are one output, and the teacher's aim and fire odds exist only given a body. Proposed for the pull: read the teacher's aim and fire with the **student's** played body and drawn steps. The student's hands need the same order from the first update (rule 4) |
| **The aim's dice have a memory**: turn and pitch are drawn at a lean that keeps 82% of itself a frame (127 ms, the hand's lag); a per-player setting saved with the network | The pull is on odds, not draws, so it is unchanged. The student's draw uses the same one function and keeps a lean per seat. The teacher never acts on the student's seat, so it needs no lean there |
| **Seven new inputs**: the enemy's slide across his view, left-right and up-down, each split into the enemy's part and his own; his sideways and closing speed against the line to the enemy; the time until he lands (`DETAILS.md` 3) | They are inputs the student should have by name from its first update; the teacher has them at learnt weights |
| **Hearing's "coming or going" is live for the old network too**, with the "no trend yet" flag, as W-042 designed it | W-042's "the teacher keeps 0 inside `teacher/`" is replaced: teacher and student read the same input |
| **Deleted**: the seven "ways" inputs and the gauntlet ammo input (always 0) | Gone from the teacher's input row |
| **Each network plays under its own saved settings in every seat** | As rule 10; the teacher's per-player settings now include the dice's memory and the movement network's factor |

## 3. Checked in code, useful to the meld (`EVIDENCE.md` 7)

- The pay is booked in three parts: items, fight (damage, frags, deaths), win (the judge). In 3.0c the item picker saw items and
  win only.
- `CONTEST_W` and `CEDE_W` are 0 in 3.0c's settings, so the pay line that reads the enemy's drawn target pays nothing (the review's
  answer to `MELD.md` 8's open point; the settings were checked, the pay line's code was not).
- `KEY_EVERY` is 1: the keys are read every frame.
- Not checked: that the fight options are never chosen in 3.0c; that the judge's item term pays for being nearer the big items.

## 4. Proposed for the new network, not decided (`FIGHT_PLAN.md` section 5)

- **The hands:** one network, nothing bolted on; the body as a single output over every key combination (walk included), then
  aim, then fire; the slide inputs; ways only as inputs, never as a push on his keys. Open for the hands' page: the size and form
  of the layers that read the body, whether fire comes after aim, how a locked finger is scored over the joint body.
- **The head:** each item row also holds the enemy's seconds to it and whether the way crosses his line of fire; the enemy row
  holds the brain's forecast of a fight started now (a new brain output trained on what happened).
- **The pay after the judge:** the item pay decided on 12-05 (the change in the stack difference) fades to zero within that run;
  the critic carries what a stack is worth.
- **Opponents:** the league and opponents trained to beat him come first after the pay; two collectors do not punish each other.
- **Four rules** proposed for every design: in contact only his own network moves him; the enemy is a real destination and a
  real object of his inputs; body, aim and fire are one choice; items are worth only what they do for fights and wins.

## 5. Risks the meld should know

- 3.0d may end with his share on the enemy little moved (his score for it starts far below the item scores, and the slow plan
  pulls against it). Then the teacher is still a collector on that row, and the meld's own pay has to carry it.
- His lightning may be worse at 3.0d's end than at 3.0c's (the dice make wide, two-sided odds cost hits before he narrows them).
- The shake may survive narrow odds: full-speed steps flipped left and right to drive the hand's lag. Then the hand is the
  question, and that is the owner's to reopen.
