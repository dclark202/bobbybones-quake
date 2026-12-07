# 3.0d: the numbers the card rests on, and where each was read

"First repository" is `C:\Users\dacla\Documents\gh\BobbyBones` (3.0c ran there at commit `47f2017`). "Carry" is this repository's
branch `carry` at `01790e2`, the same game split into files. Read by the design session on 2026-12-07 unless a line says otherwise.

## 1. He does not choose the enemy

From the last row of `data/sim_runs/duel_gru_3_0c/metrics.jsonl` (first repository; update 145; training games, his counted seats):

| Number | The row's field |
|---|---|
| Target "the enemy" 3.6% of the time; mega 15.9, red armor 22.3, rocket 7.8, rail 4.1, lightning 14.6, yellow armors 11.1 + 7.9 (items 83.7%); holding places 3.7 + 2.1 + 2.5 + 1.3 + 1.6 + 0.6 + 0.4 + 0.2 (12.4%); none 0.2 | `intent.share` |
| Trips 75.49 a player-minute; reached 9.4%; abandoned 87.3%; died 1.9% | `intent` |
| In contact, 71,862 changes of target, 4,108 of them to "the enemy" (5.7%); 8,908 contacts | `contact` = [new contacts, free ones, readings in a free contact, changes, changes to the enemy]; the order read from carry `game/game_targets.py` 1008-1009 |
| Headed for the enemy: ahead on stack 4.85% of readings, level 2.68%, behind 1.6%, all 3.32% | `fight.lever.by_state.*.headed_for_enemy` (what "ahead" and "headed for" mean in code: not read) |
| Size of the item scores 19.54; the fight lever's add 0.45 (largest 1.75) | `fight.sizes` |
| The enemy in view 19.7% of the time; fire in view 66.5% | `visible`, `fire_in_view` |
| Frags 2.571 a match-minute; 83% lightning, 12% rockets | `frags_per_match_min`, `frag_share` |

The pay by size (`pay_terms.size_share`, the trainer's own books): the win part (the judge) 42.5%; damage dealt 13.9, damage
taken 11.0, frags 11.2, deaths 7.2 (combat 43.3%); mega 2.8, red armor 4.4, yellow 2.7, other items 1.0, the big items' order
2.4, decay 0.7 (items 14.0%). The pay's code was not read line by line; the term booked as `big_order` is taken to be
`BIG_PICK_SEQ`.

The judge (carry `game/win_judge.py`, its head): his chance of winning from the lead in frags and "the stack edge in frags",
which rises with his health, armor and weapons. So a pickup raises it at once.

## 2. Where "the enemy" leads, and who moves his legs (W-047; a worker's reading, its deciding lines checked by the design session)

- First repository `sim/duel_env.py` `_trip_goal`, docstring 8102-8106: "the way does NOT lead to where he believes the enemy is.
  It leads to the route goal nearest in seconds to that believed place: an item's place or ... a holding place".
- `note_hunt` 13474-13476: seeing the enemy marks the hunt "arrived, not ended".
- `sim/train_duel_rnn.py` 3481-3506: the movement network (66 inputs, 256, 256, 17 outputs) under `NO_SWITCH 1` never drives him;
  on rows with a way it adds into his memory's input (`legs_door`, weight size 8.709) and onto his own scores (`legs_gate`, a
  learnt weight per output times the branch's choice; `legs_motor`, a layer from the branch). `sim/legs_unify.py` 9-14: the
  outputs it adds to are forward, sideways, vertical, turn, walk, zoom; crouch reads the floor of -10.
- Not measured: the size of those adds in contact; the share of contact frames with a way.

## 3. The aim

From 3.0c's checks (`data/sim_runs/duel_gru_3_0c/watch/watch.log`, first repository; the table is in `../3.0c/REPORT.md`):

| | 3.0c's end | For scale |
|---|---|---|
| Record against 2.2e's end in 3.0c's game | 177-23 | |
| Lightning / machine gun / rocket hit rate | 42.0% / 37.2% / 46.7% | 2.4i 37-41% hitscan; 3.0b lightning 17%, rockets 45.5% |
| The view's change of speed, typical / large, degrees a frame | 1.23 / 4.27 | 2.4i 0.61 / 2.2; people 0.4-0.5 / 1.4-1.9 |
| Share of his view speed the enemy's motion explains | 0.36 | 2.4i 0.55; people 0.26-0.56 |
| Spread of his turn odds; most likely step the fastest | 4.65 degrees a frame; 29% of frames | 3.0b 5.6; 34% |
| Jitter; above 8 Hz; reversals | 2.79; 14%; 18.6 a second | The owner 0.91; the pros 1.37 |

From `docs/research/AIM.md` section 2 (3.0b): his odds have weight on both left and right on 39% of frames; the average of his
odds flips direction 9.3 times a second; a calm aimer given 5.6 degrees a frame of random spread reproduces his shake.

The hand: carry `game/game_hand.py` 8-18 and 325-345, `game/game_base1.py` 143, 247, 378. The model: `dice_model.py`.

Every output is drawn on its own each frame: first repository `sim/train_duel_rnn.py` 9078 (`torch.stack([d.sample() for d in
dists(lo)], -1)`); the checks `sim/test_suite.py` 1224 and the server `plugins/netpass.py` 1175 by `docs/research/AIM.md`, not
re-read.

## 4. What he is told today about body and aim

Carry `game/inputs_declared.py`: the `enemy` group (place and speed turned to his facing, as old as his reaction time; the angle
from his crosshair), `his movement` (his speed and its direction against his view, "for strafe jumping"), `own hands` and `keys
held and waits` (keys held, fingers free). No input holds the enemy's slide across his view, his own part of it, or what a key
would do to it.

## 5. The earlier "nobody strafe-aims" result

First repository `docs/archive/versions/v0.3.8/RUN_v0.3.8.md` section 6 and `REPORT_FINDINGS_2026-10-20.md` section 5 (found by
the worker, W-047): one share with no time shift over all lightning frames at 150-700 units; 110 seconds of the owner's play; its
script is in neither repository. The owner's word stands over it (W-048).

## 6. Not read, not measured

- The fight options' code (`_cmb_points`, the fight network) and what the old network does with their inputs.
- The item picker's and the slow plan's training.
- The pay's code line by line; what a frag and a death pay.
- How many standing points each map has (the size of the ways between any two points).
- How narrow his turn odds are on the frames before a rocket shot.
- The size of the movement network's adds in contact.
- No recording was measured for strafing: W-047's measurement was stopped on the owner's word before any table.

## 7. The second agent's findings, checked by the design session (2026-12-07)

| Finding | Checked where | Holds? |
|---|---|---|
| The item picker's pay is items + win; no fight pay | carry-trainer `teacher/train/trainer30.py` 4612, 5615-5617; first repository `sim/fight22.py` 19-27, 46-61 | Yes. One correction: fights are not wholly unseen, since the judge's win pay moves with frags and with the stacks |
| The hands' gradient on the target's choice is removed in full | `trainer30.py` 7211-7214; `H2_PG` 1.0 in 3.0c's settings in force | Yes |
| `big_order` is weapon pay | carry-trainer `game/game_step.py` 245-253, `game/game_pay.py` 768-779 | Yes. The first draft's F was wrong |
| Seeing the enemy marks the hunt done | carry-trainer `game/game_senses.py` 965-975 | Yes |
| `KEY_EVERY` 1; `CONTEST_W` and `CEDE_W` 0; `JUDGE_PAY` on | carry-trainer `settings/game.toml` 113, 179, 181, 205 | Yes |
| The slow plan's pull is `pull_g` 2.0 x log(forecast, floor 0.01) | `settings/train30.toml` 174-175 | The setting, yes; its code path not read |
| The judge's item term pays for being nearer the mega and red armor | not checked | Open |
| Fight options never chosen in 3.0c; standing points 849 to 1,827 a map; crouch and walk share a finger | not checked | Open; for the build |

## 8. The build's first stage (W-059; branch `d30`, commits f8dd7ce to 142d6fe; a worker's report, spot-checked)

New files only, each with its test, all passing: `game/ways_between.py` (the ways equal the game's item tables to the bit on
every goal row of all ten maps; built in 0.7 to 7.1 s a map, 80 MB on disk for both graphs), `game/aim_dice.py` (exact on a
million even slices, worst 8.7e-7; the lean's frame-to-frame link 0.8210 at 127 ms), `game/keys_will_play.py` (equal to what
the game played on every one of 192,000 seat-frames of four recordings; the drawn keys differ from the played ones on 5,621 to
88,257 of 48,000 x ... seat-frames a recording, so the function is not the draw), `game/inputs_slide.py` (each input against its
definition; on a recorded game the inputs' slide matches the delayed true slide at 0.977), `game/hearing_trend.py`,
`teacher/train/move_aim.py` (every add exactly zero at the start; the learner's odds equal the played ones; the size cost
reaches the part and nothing else). Run again by the design session: `tests/d30/test_move_aim.py` and `test_aim_dice.py`, 0
failures. Checked in code by the design session: `trainer30.py` 133-135 (a trip's end leaves arrivals out), `game_senses.py`
970-974.
