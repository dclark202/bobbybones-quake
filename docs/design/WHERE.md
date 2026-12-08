# Where things are

One page: every folder and file group of the repository, what it does, and whether it **stays** after the meld (3.1: the new network,
built new) or **leaves** with the teacher (carried from the first repository for 3.0c's network, or built for 3.0d on that network).
The owner, 12-07 (`WORKLOG.csv` W-064): legacy code may be rough but must be organised; all of `teacher/` leaves at the meld. Written at
the integration of 3.0d (branch `d30i`). What is current (runs, the best network) is `STATE.md`'s, not this page's.

## The tree

| Folder or files | What it does | After the meld |
|---|---|---|
| `CLAUDE.md`, `STATE.md`, `WORKLOG.csv`, `DEVIATIONS.md`, `BACKLOG.md` | The rules, what is current, everything done, what is built differently from what was asked, open work | stays |
| `SPEC.md` | What plays: every input, output, goal, pay and limit, written by `tools/spec_writer.py` from the code and the settings | stays (rewritten for the new network) |
| `settings/game.toml` | The game: one file (rule 6), with the per-player block `[player.*]` (eyes, hand, keys, senses, targets) every seat plays unless a network's own saved block is laid over its seats | stays |
| `settings/interpreter.toml`, `settings/__init__.py` | The pinned interpreter (Python 3.12.7, numpy 2.0.2, scipy 1.13.1); the settings loader, the data folder (`QLBOT2_DATA`, `QLBOT2_QSIM`) | stays |
| `settings/train30.toml` | The carried trainer's every value (3.0c's); a run's own values are in its `run.toml` | leaves |
| `game/` | The game (the simulator): the world, the hand, the keys, the senses, the pay, the named inputs (`inputs_declared.py`, `inputs_groups.py`), one code path for the simulator and the server | stays |
| `game/engine/` | The movement engine's C source and build (`qsim.dll` is in the data folder) | stays |
| `game/game_seats.py` | The per-player settings a value a seat (`seat(name)`), `set_seat_block`: a network's saved block on its seats (rule 10) | stays |
| `game/settings_30c.py` | The value each name 3.0d added had in 3.0c's game (`BEFORE_30D`): what a save made before 3.0d plays | leaves (with the 3.0c-era saves) |
| `game/aim_dice.py`, `game/keys_will_play.py`, `game/ways_between.py`, `game/enemy_way.py`, `game/hearing_trend.py`, `game/inputs_slide.py` | 3.0d's game pieces: the aim's dice with a memory, the keys that will play (the game's own finger rule), the ways between any two standing points, "the enemy" leading to his believed place, hearing's coming or going, the slide inputs | stays |
| `game/inputs_teacher_only.py` | Input groups only the teacher's list reads (made from the pros' data: the jump ahead, the blind-shot places, the holding places) | leaves |
| `teacher/` (top level) | 3.0c's network in torch (`torch_policy.py`: its `Policy`, `load()`, the one loader) and its modules copied from the first repository (attention, brain, belief, item picker `head2.py`, slow plan, tracker, fight lever `fightnet.py` with its numpy `lever_add` the checks call, ...); `inputs_30c.py`: list 30c by name, which list 30d is made from | leaves |
| `teacher/proof/` | The teacher's carry proofs that still run (6a: `torch_ref.py`, `torch_drive.py`, `torch_mine.py`; `summarize_5a.py`, `cov_functions.py`, `ref_check_cov.py`, `make_inputs_30a.py`, which writes the removed list 30a) | leaves |
| `teacher/train/trainer30.py` | The carried trainer of 3.0c's network, with 3.0d's wiring (the part, the dice, the fight pay, per-seat blocks) | leaves |
| `teacher/train/draw30.py` | **The frame's draw, for play and training alike**: the part's adds, every output drawn, the keys that will play (only for seats whose network has the part), the aim through the dice, fire by its coupling, the log-probabilities. The trainer's rollout and the checks' player both call it (rule 9) | leaves (the new network's draw is built new, as one) |
| `teacher/train/move_aim.py` | 3.0d's movement-and-aim part, bolted beside the hands, additive, with its size cost | leaves |
| `teacher/train/inputs_30d.py` | List 30d by name (the run's one input list: 3.0c's without the deleted eight, with the eight new), and the conversion of a 3.0c save to it (`start_from_30c`) | leaves |
| `teacher/train/save30.py` | What a save must hold to play (`check_config`), its input statement (list 30d only), its `[player]` block (a name it lacks: 3.0c's value) | leaves |
| `teacher/train/make_start_30d.py` | 3.0d's start folder from 3.0c's end: every save converted to list 30d, each with its block | leaves |
| `teacher/train/game30.py` | The game as the trainer reads it (`E_`): the game plus list 30d | leaves |
| `teacher/train/settings30.py`, `start30.py`, `folded.json` | The trainer's settings loader (a run's own file, schedules on the run's own clock, the folded branches refused), the start's checks and copies | leaves |
| `teacher/train/proof/` | The trainer's carry proofs (`run_here.py`, `probe.py`, `patch.py`, `compare.py`: a run of the trainer in a copy, compared quantity by quantity; `draw30_*`: the draw's proofs; `test_settings30.py`) | leaves |
| `checks/run.py`, `checks/arena.py`, `checks/trainer_entry.py`, `checks/view_readouts.py` | The checks: 200 games of a save against the control, one game a process, each side's seats under its own saved block; the trainer's hidden entry; the view's readouts | stays (the player they drive changes at the meld) |
| `checks/torch_seats.py` | The checks' one player: a save through `torch_policy.load` and `draw30.frame` | leaves |
| `checks/d30_readouts.py` | 3.0d's card readouts at every check | leaves |
| `checks/proof/` | The carry's proofs of the checks against the first repository's | leaves |
| `tests/replay/` | The game replayed from recordings, equal to the first repository's (the proof of the carry and of every game change) | stays |
| `tests/names/` | A test for each input's, output's and pay's name (rule 8): `python -m tests.names --jobs 4` | stays (its inputs' list grows with the new network) |
| `tests/test_inputs_declared.py`, `tests/known_faults.py` | Every input declared once, the statements' names declared; the old code's known faults, each with its test, kept visible | stays |
| `tests/d30/` | 3.0d's tests: the game pieces' (`test_aim_dice`, `test_keys_will_play`, `test_ways_between`, `test_enemy_way`, `test_hearing_trend`, `test_inputs_slide`, `test_faults_30d`, `test_seat_settings`: stay with their pieces), the network's (`test_move_aim`, `test_start_30d`: leave), `replay_30c.py` (the replay at 3.0c's values), `measure_new_inputs.py` | partly |
| `tools/spec_writer.py`, `tools/run/reaper.py`, `tools/train30_start.ps1`, `tools/train30_stop.ps1` | SPEC.md's writer; a run's helpers end with it; the carried trainer's start and stop | stays (the start and stop scripts leave with the trainer) |
| `docs/design/` | One page per part and plan (`GAME.md`, `MELD.md`, `MELD_FROM_3.0D.md`, `STRATEGY_PLAN.md`, `FIGHT_PLAN.md`), the carry's record (`CARRY_*.md`), this page | stays (the carry's pages as history) |
| `docs/runs/<run>/` | A run's card, details, start and stop, run file, report; `_template30/` a run file for the carried trainer | stays |
| `docs/research/` | How the game works, how the best play it, how other bots learnt it | stays |
| `data/` (not in git) | The game's data (`data/game`), recordings and proofs (`data/carry`), the runs (`data/runs`: start folders and run folders). Holds junctions: never a recursive delete | stays |

## Where each 3.0d piece lives

| Card | Piece | Where |
|---|---|---|
| A1 | "The enemy" leads to his believed place; sight marks the arrival only | `game/enemy_way.py`, `game/game_targets.py`, `game/game_senses.py`; per seat `ENEMY_WAY` |
| A1 | The ways between any two standing points | `game/ways_between.py` (tables in `data/game/ways_between/`) |
| A3 | The holding places out of his targets | `teacher/torch_policy.py` (the mask, `HOLD_OUT`); per seat `HOLD_TARGETS` in `settings/game.toml` (the trainer reads the game's value) |
| B | The movement-and-aim part | `teacher/train/move_aim.py`; in the trainer `move_aim`, `move_aim_cost` (`docs/runs/3.0d/run.toml` [settings]) |
| B2 | The keys that will play | `game/keys_will_play.py`, called by `teacher/train/draw30.py` for the seats whose network has the part |
| C1, C2 | The slide inputs | `game/inputs_slide.py` |
| C3 | Hearing: coming or going | `game/hearing_trend.py`; per seat `HEAR_TREND` |
| D | The aim's dice with a memory | `game/aim_dice.py`, drawn in `teacher/train/draw30.py`; the memory `AIM_DICE_MEMORY_MS` (the run's schedule `aim_dice_memory_ms`, written into the save's block) |
| D3 | One draw for training and the checks | `teacher/train/draw30.py` (the rollout's lines replaced by it: `teacher/train/proof/draw30_swap.py`) |
| E | The deleted inputs, list 30d, the two faults fixed | `teacher/train/inputs_30d.py`; `NOISE_DELAYED`, `ENEMY_ITEM_SEEN` per seat |
| E | Every network under its own saved block in every seat | `game/game_seats.py` `set_seat_block`; the trainer's workers' `seat_block`; `checks/arena.py` |
| F | The item picker paid for fights | the trainer's `h2_cpay` (schedule in `run.toml`) |
| Start | 3.0c's end and its league converted to list 30d | `teacher/train/make_start_30d.py` -> `data/runs/start_30d_from_30c/` |
| Checks | 200 games against 3.0c's end, the card's readouts | `checks/trainer_entry.py`, `checks/run.py`, `checks/torch_seats.py`, `checks/d30_readouts.py` |
