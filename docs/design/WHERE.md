# Where things are

One page: every folder and file group of the repository as it stands on `main` after the clean-up of 2026-12-08, what each does,
and whether it **stays** after the meld (3.1: the new network, built new) or **leaves** with the teacher (3.0c's network and its
trainer, carried from the first repository, with 3.0d's changes). The owner, 12-07 (`WORKLOG.csv` W-064): all of `teacher/` leaves
at the meld. What is current (runs, the best network) is `STATE.md`'s, not this page's.

**Where the meld's code will live: not decided.** `docs/design/MELD.md` section 3.1 proposes that the teacher stays a sealed folder,
`teacher/`, beside the student while the student learns, and leaves with everything only it needs. `STATE.md` names a unified
`server/` on the one code path for phase 2. No folder for the student's network or its trainer is decided; there is no code for the
meld yet.

## The root

| Files | What they are | After the meld |
|---|---|---|
| `CLAUDE.md`, `STATE.md`, `WORKLOG.csv`, `DEVIATIONS.md`, `BACKLOG.md` | The rules, what is current, everything done, what is built differently from what was asked, open work | stays |
| `SPEC.md` | What plays: every input, output, goal, pay and limit, written by `tools/spec_writer.py` from the code and the settings (`--check` compares) | stays (rewritten for the new network) |
| `.claude/agents/opus-worker.md` | The worker sessions' definition | stays |

## `settings/`: the one settings file (rule 6)

| Files | What they do | After the meld |
|---|---|---|
| `game.toml` | The game, with the per-player block `[player.*]` (eyes, hand, keys, senses, targets) every seat plays unless a network's saved block is laid over its seats | stays |
| `interpreter.toml`, `__init__.py` | The pinned interpreter (Python 3.12.7, numpy 2.0.2, scipy 1.13.1); the loader, which refuses another interpreter and finds the data folder (`data/game`, the engine `data/game/qsim.dll`; `QLBOT2_DATA`, `QLBOT2_QSIM` override them) | stays |
| `train30.toml` | Every value of the carried trainer (3.0c's); a run's own values are in its `docs/runs/<run>/run.toml` | leaves |

## `game/`: the simulator (one code path for the simulator and the server)

The game object is `DuelEnv` (`duel_env_ffa.py`, `new_game`); its methods are split by topic over the `game_*.py` files; the shared
constants are in the three `game_base*.py` parts, each re-exporting its pieces.

| Files | What they do | After the meld |
|---|---|---|
| `duel_env_ffa.py` | Builds a game from the settings file (`new_game`) and assembles `DuelEnv` from the topic files | stays |
| `game_base1.py` (`_const`, `_aim`, `_weap`), `game_base2.py` (`_keys`, `_win`, `_pay`), `game_base3.py` (`_aim6`, `_instr`, `_route`) | The shared names: constants, weapon rules, intents and ways, keys, whole games and win pay, pay tables, the aim's stages, item definitions, the walking map's routes | stays |
| `game_setup.py`, `game_setup_arena.py` | The build of a game (engine, items, routes, fingers, bodies) and a seat's new life | stays |
| `game_step.py` | One frame (`step`) | stays |
| `game_hand.py`, `game_keys.py`, `aim_dice.py`, `keys_will_play.py`, `game_seats.py` | The hand and eyes (mouse, pad, sight error, flinch); the fingers' limits; the aim's draw with a memory (3.0d); the keys that will play (3.0d); the per-player settings a seat (`seat()`, `set_seat_block`, rule 10) | stays |
| `game_senses.py`, `game_senses_sight.py`, `game_senses_hearing.py`, `game_senses_hunt.py`, `hearing_trend.py`, `pvs.py` | Sight, hearing (with 3.0d's coming or going), beliefs of the enemy, the map's visibility set | stays |
| `game_weapons.py`, `game_weapons_proj.py` | Fire, hits, splash, projectiles, knockback, dropped weapons | stays |
| `game_pay.py`, `game_pay_combat.py`, `game_pay_items.py`, `game_pay_win.py`, `win_judge.py` | The pay terms and their books; the win judge | stays |
| `game_rounds.py`, `game_rounds_end.py`, `game_drills.py`, `game_scripted.py` | Rounds (whole games, overtime, the pros' starts), the drills, the scripted players | stays |
| `game_targets.py`, `game_targets_fight.py`, `game_targets_intent.py`, `game_targets_route.py`, `enemy_way.py`, `ways_between.py` | His target (the item picker's reading) and the rules and teachers that label it, the fight options, the trips; "the enemy" leading to his believed place and the ways between any two standing points (3.0d) | the target rule is the teacher's (`MELD.md`: the student has none of it); the ways stay |
| `game_inputs.py`, `game_inputs_belief.py`, `inputs_groups.py`, `inputs_groups_world.py`, `inputs_slide.py` | The inputs: `observe()`, the frame's record, one function a group; the slide inputs (3.0d) | stays |
| `inputs_declared.py`, `inputs_decl_own.py`, `inputs_decl_world.py`, `input_kinds.py` | Every input declared once: group, name, what it holds, unit, range, sense | stays (grows with the new network) |
| `inputs_teacher_only.py` | The input groups only the teacher's list reads (made from the pros' data) | leaves |
| `game_truth.py` | The truth labels the trainer learns from, and the counters | stays |
| `game_legs.py`, `game_jumps.py`, `game_jumps_plan.py`, `jump_links.py`, `rocket_jumps.py`, `movement_env.py`, `movement_nav.py` | The old movement network's inputs and labels; jump and rocket-jump practice and planning; the pros' jumps as links; the walking map's fields | the movement network leaves (`MELD.md`: no movement network); the walking map stays |
| `qsim.py`, `engine/` | The engine's Python side; its C source (`engine/q3/`, `sim_api.c`) and `engine/build.bat` (writes `data/game/qsim.dll`) | stays |
| `paths.py`, `fastnp.py`, `zonemap.py` | The data folder's paths (the settings loader's); numpy's norm and stack without their Python layers; a map's zones | stays (`fastnp.py` and `zonemap.py` have copies in `teacher/`) |
| `settings_30c.py` | The value each per-player name 3.0d added had in 3.0c's game (`BEFORE_30D`): what a save made before 3.0d plays | leaves (with the 3.0c-era saves) |
| `DATA_FILES.tsv` | The manifest of the game's data files in `data/game/repo` (path, bytes, sha256); no code reads it | stays |

## `teacher/`: 3.0c's network (all of it leaves at the meld)

| Files | What they do |
|---|---|
| `torch_policy.py`, `policy_check.py` | 3.0c's network in torch (`Policy`, `load()`, the one loader); a save's checks and layout |
| `attn.py`, `belief.py`, `btoken.py`, `ahead.py`, `track.py`, `track_z.py`, `tracker.py`, `control.py`, `win_value.py`, `slowplan.py`, `rule_fade.py`, `legs_unify.py` | The network's modules copied from the first repository at 3.0c's code: attention, the brain, its token, the readouts, the slow plan, the movement branch |
| `head2.py`, `head2_np.py`, `head2_torch.py`, `head2_train.py`, `h2freeze.py` | The item picker (the strategy head) |
| `fightnet.py`, `fight22.py`, `change_kinds.py` | The fight lever; the change-of-target readouts |
| `inputs_30c.py`, `_inputs_30c_n1.py`, `_n2`, `_s1`, `_s2` | List 30c: the 907 inputs 3.0c's network reads, by the game's declared names, and the flattening |
| `fastnp.py`, `zonemap.py` | Copies of `game/`'s (see above) |

## `teacher/train/`: the carried trainer, with 3.0d's changes (all of it leaves at the meld)

| Files | What they do |
|---|---|
| `trainer30.py` | The entry: `python teacher/train/trainer30.py docs/runs/<run>/run.toml` |
| `start30.py` | A start's checks (interpreter, settings, run file, modules, checks, start folder) and the run folder; prints the command `tools/train30_start.ps1` launches |
| `settings30.py`, `folded.json` | The trainer's settings and a run's own file (schedules on the run's clock); `folded.json` lists the settings whose other values take a deleted branch, refused |
| `ctx30.py` | The trainer's shared state and tensor transfers |
| `game30.py`, `inputs_30d.py` | The game as the trainer reads it (`E_`) with list 30d; list 30d by name and the conversion of a 3.0c save to it |
| `setup_net30.py`, `setup_heads30.py`, `setup_layout30.py`, `setup_league30.py` | The network, its optimisers and resume; the side heads; the workers and shared memory; saves, the league and the opponents |
| `pre_rollout30.py`, `rollout30.py`, `rollout_step30.py`, `worker30.py` | Before a rollout (schedules, opponents, the check launcher); the 384-frame rollout; its per-frame steps; the worker processes that step the games |
| `draw30.py` | The frame's draw, one body of code for the rollout and the checks (rule 9) |
| `move_aim.py` | 3.0d's movement-and-aim part beside the hands |
| `ppo_prep30.py`, `ppo_loss30.py`, `ppo_epoch30.py` | Before the epochs (forward pass, advantages, labels); the losses; the minibatch loop and the optimiser steps |
| `aux_fight30.py`, `aux_labels30.py`, `aux_track30.py` | The side learners' labels and steps (fight lever, hindsight labels, tracker) |
| `metrics30.py`, `metrics_build30.py`, `metrics_tail30.py` | After the epochs: the side learners, the record a update (`metrics.jsonl`) and the save |
| `save30.py` | What a save must hold to play, its input statement, its `[player]` block |
| `make_start_30d.py` | 3.0d's start folder from 3.0c's end: every save converted to list 30d, each with its block |

## `runtime/`

| Files | What they do | After the meld |
|---|---|---|
| `fast_dist.py`, `shm_pool.py` | A categorical distribution over logits for the trainer and the checks; shared-memory slots for the workers' arrays | not decided (written for 3.0d; the trainer and the checks import them) |

## `checks/`: 200 games against the control (rule 21)

| Files | What they do | After the meld |
|---|---|---|
| `trainer_entry.py`, `run.py`, `arena.py`, `view_readouts.py` | The trainer's hidden entry for a check; a check of N games over the maps, one game a process; the arena that plays one map's games; the view's readouts | stays (the player they drive changes) |
| `torch_seats.py` | The checks' one player: a save through `torch_policy.load` and `draw30` | leaves |
| `d30_readouts.py` | 3.0d's card readouts at every check | leaves |

## `tests/`

| Files | What they do | After the meld |
|---|---|---|
| `test_inputs_declared.py` | Every input declared once and made where declared; the statements' names declared | stays |
| `known_faults.py` | The old code's known faults, each with the test that shows it (read by the names' suite and `SPEC.md`) | stays |
| `names/` | One test per input, output and pay name (rule 8): `python -m tests.names --jobs 4` | stays (grows with the new network) |
| `replay/` (`play.py`, `common.py`, `narrowed.py`, `renamed.py`) | The game replayed from the carry's recordings (`data/carry/rec`), compared on every frame; `common.py`'s pin is also the names' runner's | stays while the recordings are 3.0c's game |
| `d30/` | 3.0d's tests: the game pieces' (`test_aim_dice`, `test_keys_will_play`, `test_ways_between`, `test_enemy_way`, `test_hearing_trend`, `test_inputs_slide`, `test_faults_30d`, `test_seat_settings`: stay with their pieces), the network's (`test_move_aim`, `test_start_30d`: leave), `replay_30c.py` (the replay with every seat at 3.0c's values), `drive.py`, `measure_new_inputs.py` | partly |

## `tools/`

| Files | What they do | After the meld |
|---|---|---|
| `spec_writer.py` | Writes `SPEC.md` | stays |
| `run/reaper.py` | Ends a run's helpers when the trainer ends (started hidden by the start script) | stays |
| `train30_start.ps1`, `train30_stop.ps1` | The carried trainer's start (dry run, then the trainer and the reaper, hidden) and stop | leave with the trainer |

## `docs/`

| Folder | What it holds | After the meld |
|---|---|---|
| `design/` | One page per part and plan (`GAME.md`, `MELD.md`, `MELD_FROM_3.0D.md`, `STRATEGY_PLAN.md`, `FIGHT_PLAN.md`), the carry's record (`CARRY_PLAN.md`, `CARRY_CUTS.md`, `CARRY_REPORT.md`, `CARRY_TRAINER.md`: history), this page | stays |
| `research/` | How the game works, how the best play it, how other bots learnt it, aim | stays |
| `runs/` | One folder a run (`3.0c/`: its records and the play-test server's page and image recipe; `3.0d/`: card, details, evidence, reviews, the dice model, run file, start); `_template30/run.toml` | stays |
| `BRIEF_3.0c.md`, `BRIEF_3.1.md` | The first repository's briefs for 3.0c and for the meld | stays |

## `data/` (not in git; holds junctions elsewhere in the project's history: never a recursive delete)

| Folder | What it holds |
|---|---|
| `data/game/` | The game's data: `repo/` (`data/`, `docs/`, `sim/`: the maps, nav files and other files at the first repository's paths), `ways_between/` (3.0d's tables), `qsim.dll` |
| `data/runs/` | `start_30c_end` (3.0c's end), `start_30d_from_30c` (3.0d's start folder); a run's folder is made here |
| `data/carry/` | The carry's recordings (`rec`, read by `tests/d30` and the replay; `rec_whole`), a copy of `qsim.dll`, and old tree copies of the carry |
| `data/aim_research/`, `data/reads/` | The aim measurements of 2026-12 and their scripts; notes read while carrying |

## Where each 3.0d piece lives

| Card | Piece | Where |
|---|---|---|
| A1 | "The enemy" leads to his believed place; sight marks the arrival only | `game/enemy_way.py` (a part of `DuelEnv`); per seat `ENEMY_WAY` |
| A1 | The ways between any two standing points | `game/ways_between.py` (tables in `data/game/ways_between/`) |
| A3 | The holding places out of his targets | `teacher/torch_policy.py` (the mask); per seat `HOLD_TARGETS` in `settings/game.toml` |
| B | The movement-and-aim part | `teacher/train/move_aim.py`; the trainer's `move_aim`, `move_aim_cost` (`docs/runs/3.0d/run.toml` [settings]) |
| B2 | The keys that will play | `game/keys_will_play.py`, called by `teacher/train/draw30.py` for the seats whose network has the part |
| C1, C2 | The slide inputs | `game/inputs_slide.py` |
| C3 | Hearing: coming or going | `game/hearing_trend.py`; per seat `HEAR_TREND` |
| D | The aim's dice with a memory | `game/aim_dice.py`, drawn in `teacher/train/draw30.py`; the memory `AIM_DICE_MEMORY_MS` (the run's schedule `aim_dice_memory_ms`, written into the save's block) |
| D3 | One draw for training and the checks | `teacher/train/draw30.py` |
| E | The deleted inputs, list 30d, the two faults fixed | `teacher/train/inputs_30d.py`; `NOISE_DELAYED`, `ENEMY_ITEM_SEEN` per seat |
| E | Every network under its own saved block in every seat | `game/game_seats.py` `set_seat_block`; the trainer's workers' `seat_block`; `checks/arena.py` |
| F | The item picker paid for fights | the trainer's `h2_cpay` (schedule in `run.toml`) |
| Start | 3.0c's end and its league converted to list 30d | `teacher/train/make_start_30d.py` -> `data/runs/start_30d_from_30c/` |
| Checks | 200 games against 3.0c's end, the card's readouts | `checks/trainer_entry.py`, `checks/run.py`, `checks/torch_seats.py`, `checks/d30_readouts.py` |
