---
name: add-input
description: Add, change or correct something he is told - an input, a column of the weapon or item rows, a fact after the turn, a lesson's target - so that it is fair, right on every map, the same on the server, tested by name and switched on. Use for any change to what the network reads, and when an input is suspected of being wrong.
---

# Add or correct an input

Wrong inputs have cost more here than missing ones: the map graphs, the enemy's predicted place and what he senses of him were all wrong for
months while runs were judged on them (W-234, W-235, W-244).

## 1. The question

Write one line: which choice of his turns on this, and what he cannot tell today. If the fact is already there in pieces (a reach, a sum, a
time), give it directly; do not ask his memory to work it out. Check `docs/HISTORY.md` for the idea.

For an aim input, ask what this weapon's own aim question is: lightning follows, the rail flicks, rockets lead and splash. Plasma and grenades
take the rockets' kind of input, the shotgun the rail's.

## 2. The rules

- **Fair:** only what a person could see, hear or remember at that moment, as late as he sees it, with his sight error. Nothing read from the truth.
  A fact that depends on the enemy has a "known" flag, and is 0 and unknown when he cannot know it.
- **One computation:** if the game works the number out already, read it there. `game/enemy_ahead.py` is the only place that predicts the enemy.
- **One code path** for training, the checks and the server.
- **Declared once by name,** in its group (`game/inputs_declared.py`) or as a column (`game/weapon_rows.py`), never by position.
- **Its scale** is measured on recorded play before the start. A column that sits at its limit carries only a sign (ex_3.0_2's fine columns, clipped
  on 96% of frames).
- **Starts at zero weight,** so the network plays as before until it learns. A correction of a wrong input is the exception: it changes the
  start, and that is right.
- **A switch saved with the network** when old networks must keep the old reading (`SEAT_AIM` in `game/duel_env_ffa.py`, `SEAT_OWN` in
  `game/game_seats.py`). Each network keeps its own layout (`teacher/policy_check.py` `LAYOUTS`).

## 3. The proof

1. A test that the column holds what its name says, against the game's own physics: fly the real rocket, run the real player. On all ten maps
   when it touches the map.
2. A test that it does not move with anything he cannot see: move a hidden enemy, and no number changes.
3. Off is identical: a replay against the commit before, to the bit (`docs/runs/ex_3.0_3/tools.toml` shows the form).
4. The checks' player and the trainer fill it alike.
5. `python tests/test_inputs_declared.py`; `python tools/spec_writer.py` writes `SPEC.md` again.
6. The server: `server/seat.py` fills it, and the frame's time is measured on one core, never beside the live server.

Tests and builds wait while a run trains, or go on the owner's word.

## 4. Switched on

The commonest fault: built, tested and left off. Put it in the card's "Settings that must be on" with its value and place, then
`python tools/sync/drift.py --card <run>`. Give it a readout (its weight, how often it is known, how often it sits at its limit) on the card.

## Keeping this skill true

When the owner corrects something this skill covers, edit it in the same turn and replace the old text.

Describes: game/inputs_declared.py, game/weapon_rows.py, game/enemy_ahead.py, game/duel_env_ffa.py, teacher/policy_check.py, tests/test_inputs_declared.py
Checked: 2026-12-22 18:02
