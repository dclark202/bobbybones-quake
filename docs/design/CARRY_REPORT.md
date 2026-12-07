# The carry, stages 0 to 4: the report

The game 3.0c trains in, brought from the first repository (its commit `47f2017`) onto branch `carry` of this repository: copied
(stage 1), built from one settings file (stage 2), cut to what 3.0c's settings run (stage 3), split into files by part (stage 4).
Every stage is proven by a fixed-seed replay against the first repository's own code. Plan: `docs/design/CARRY_PLAN.md`. Cut list:
`docs/design/CARRY_CUTS.md`. Done 2026-12-06 by an Opus worker, while 3.0c trained in the first repository: only cores 14 to 17
(affinity mask 0x3C000) at below-normal priority, no graphics card, nothing written in the first repository.

## How to run the proof

The reference recordings and the game's data files are not in git (`data/carry/rec/`, `data/game/`). With them:

    set QLBOT2_DATA=<repo>\data\game            (the default: data\game at the repository's root)
    set QLBOT2_QSIM=<a qsim.dll>                (the default: data\game\qsim.dll)
    python -m tests.replay <recording.npz> [...] [--jobs 4] [--coverage <out.json>]

**`python` must be the interpreter 3.0c trains with** (the first repository's `train.cmd` runs `%USERPROFILE%\anaconda3\python.exe`:
Python 3.12.7, numpy 2.0.2, scipy 1.13.1). Every proof here ran with it, from the worktree's root, with `QLBOT2_DATA`, `QLBOT2_QSIM`
and `PYTHONDONTWRITEBYTECODE=1` set; each child process runs the same interpreter (`sys.executable`). The game's numbers depend on
numpy's and scipy's versions: under the machine's other Python (3.13.7, numpy 2.2.6, scipy 1.16.1) the same command, commit and data
replay NOT identical. Measured (Blood Run, network recording): the nav fields' nearest-point tree (`scipy.spatial.cKDTree`, used by
`NavField.locate`) answers every one of 201,185 test points with another distance (largest 0.19 units: the old one gives distances at
float32 precision, the new one at float64) and 3 of them with another nearest node; the fields' hashes differ from the build, the
game's `_pm` from frame 245, and at frame 341 two of the movement network's inputs differ (seat 14, column 5, by 0.536). The 907
inputs and the pay stay equal on those 3,000 frames. So the replay refuses (exit 2) when the interpreter's versions are not the
reference's (`--any-env` overrides); a recording made from now on stores its own versions. numpy's and scipy's parts were not
separated (no interpreter here has one without the other).

Each recording is replayed in a process of its own and compared on every frame: the 907 inputs of every seat (3.0c's list 30c),
the movement network's 66 inputs (`legs_prep()`), the pay, the done flags, the head's events where the network asked for them, and a
hash of every attribute of the game object (its arrays, numbers, random generators' states, nested objects; a static attribute such
as a route field every 100th frame and the last). One attribute is not compared: `_pvs_key`, a cache key holding `id()` of the state
array, different in any two processes. "Identical" below means equal to the bit on all of it, on every frame.

A new reference: `python -m tests.replay.record_all --ref <the first repository's tree at 47f2017, git archive> --live
<3.0c's live_checks.json> --out <folder> [--policy net --net <3.0c's start network>]`. The recorder drives the first repository's own
trainer worker (`sim/train_duel_rnn.py`'s `worker`) through a stand-in for its pipe, so the game is built, set and stepped as 3.0c's
training does it.

## 1. The stages

| Stage | Done | Proof | Commit |
|---|---|---|---|
| 0. The reference | Yes | 20 recordings, every map, 3,000 frames (75 s) and 8 two-seat matches (16 seats) each: 10 with a fixed-seed random player (each output uniform; turn and pitch toward the enemy on 70% of the frames; fire half the frames), 10 with 3.0c's start network playing every seat on the CPU (`keep/policy_start_30c.pt`, read through the checks' player `sim/test_suite.py`, its inputs taken by name). The random player fights little (0 to 3 frags a recording); the network fights (10 to 33 frags, 4,700 to 8,300 damage a recording) | (data only) |
| 1. The copy | Yes | 10 random recordings (480,000 seat-frames): identical. Largest difference 0.0 everywhere | `962fe5e` |
| 2. The settings | Yes | 10 random recordings: identical. And every module global of the stage-1 game under 3.0c's environment equals the stage-2 game's under the settings file (1,124 names) | `d3304f0` |
| 3. The cuts, group A | Yes | 10 random recordings: identical | `1aaf8ed` |
| 3. The cuts, group B | Yes | 10 random and 4 network recordings (672,000 seat-frames): identical | `0bbdcd9` |
| 4. The split | Yes, except step and set-up into phases (section 6) | 10 random and 4 network recordings (672,000 seat-frames): identical. Then the 6 network recordings finished later (Battleforged, Campgrounds, Furious Heights, Hektik, Cure, Toxicity: 288,000 seat-frames) on the split game: identical. In all, every one of the 20 recordings (960,000 seat-frames) replays identical on the final game | `597242a` |

The network recordings of the last six maps were still being recorded when stages 1 to 3 were proven; they were replayed on the
final game (end to end: identical there means the whole chain is identical on them). No difference was found at any stage: the
largest difference on every proof is 0.0 (inputs, pay, the movement network's inputs), and no attribute of the game object differs.
Two differences met while building the harness, both in the harness: a second game built in the same process (fixed: one game a
process, section 7), and the curriculum's three values hashed before the trainer's first message in the reference (frame -1 only).

## 2. Coverage

Before the cuts: the reference recordings visit **57.4%** of the first repository's simulator's lines of code (`sim/duel_env_ffa.py`:
16,818 lines that hold code; measured with `sys.monitoring` on all 20 recordings: 9,649 lines). The
network adds little over the random player (the first 4 network recordings added 48 lines).

After the cuts and the split: the replays of all 20 recordings visit **74.6%** of the game's lines of code (`game/*.py`:
13,288 lines that hold code, 9,916 executed). The per-file counts below are from the first 14.

Kept lines never visited, by file (lines never executed / lines of code): game_drills.py 596 / 691 (rail drills, races, item runs,
courses: rounds 3.0c gives no share), movement_env.py 384 / 638 (the old movement network's own simulator: its legs never drive in
3.0c, only its inputs are made), game_step.py 362 / 1,382, game_rounds.py 331 / 861 (other round starts), game_inputs.py 289 / 831,
game_scripted.py 248 / 292 (the scripted players), game_targets.py 215 / 1,108, game_jumps.py 197 / 381 (jump practice),
game_pay.py 124 / 678, game_setup.py 78 / 1,239, input_list.py 77 / 107 (the list's build tools), game_legs.py 76 / 206,
game_senses.py 74 / 926, game_base3.py 74 / 572, the rest under 45 each. The 62 functions the reference never calls (1,571 lines) are
listed in the cut list under "Not cut, unsure"; the rest are branches inside functions that run.

## 3. The settings file

`settings/game.toml`, loaded by `settings/__init__.py` (a missing or an unknown name is an error at load; nothing under `game/`
reads the environment: the data folder's place is the loader's, `QLBOT2_DATA`, `QLBOT2_QSIM`).

- **At stage 2: 532 values** (499 the game's environment reads, 33 the trainer's arguments and its worker's set-up and curriculum
  message, e.g. REACT_MS 100, ACQUIRE_MS 175, KIND_P, LOADOUT_P, ARENA_*, CLOSE_P 0, ROUND_LEN 120, DMG_REWARD 0.005). The 20 values
  3.0c's ramp moved over updates 0 to 25 are written at their held value, each marked with its ramp ("ramped by 3.0c over updates 0 to
  25 (240 -> 600): held here at its end"). Grouped: physics, weapons, items, senses, player.eyes, player.hand, player.keys (the
  per-player block, one `[player]` table a save can carry whole; the loader lays a save's block over the file's), inputs, rounds,
  pay, labels, legs, jumps, scripted, counters, files.
- **After stage 3: 354 values.** 178 are gone: 3 at group A, 175 at group B. The literal pass met 93 on/off switches still read
  outside an `if`: 56 always on, 37 always off (194 reads made `True` or `False`); with the folds of group A (608, by 214 names,
  table in the cut list) they stopped being names, and their values left the file with the numbers no code read any more.
- **Stay because training and the checks or the server differ: 104 names** and 11 constants made from them (the list in the cut list):
  the first repository's TRAINING_ONLY names whose 3.0c value differs from the default the checks play, and NO_SWITCH.
- The live mechanism (`live_values`, `live_set`, `live_now`: values changed while a run trains) and the aim levels that made defaults
  (`AIM_LEVEL`, `AIM_PRESET`, `aim_settings`) are gone at stage 2: no defaults in code. A path is written in the file relative to the
  data folder (`data/sim_runs/legs_30a.npz`).

## 4. Size

| | Lines (the simulator module) | All of game/*.py |
|---|---|---|
| Stage 1 (the copy) | 21,314 | 23,337 |
| Stage 2 (the settings) | 21,011 | |
| After group A | 19,058 | |
| After group B | 15,694 | 17,768 (the module and 2,074 of helpers) |
| After the split | 56 (the class from its parts) | 17,848 (31 files) |

After the split no file is over 1,500 lines (the largest: `game_step.py` 1,442, `game_setup.py` 1,329, `game_base1.py` 1,302,
`game_base2.py` 1,294, `game_inputs.py` 1,261, `game_targets.py` 1,256). Four functions are over 200 lines: `step` 1,434 (in
`game_step.py`), `__init__` 1,109 (`game_setup.py`), `observe` 250, `_order_feat` 219. Speed on one core (core 14, shared with this
work's other processes, so noisy), network recording on Blood Run, 1,500 frames, 16 seats: stage 1 57.0 frames a second, after the
cuts 54.3, after the split 58.9: the split costs nothing measurable.

## 5. The engine

Rebuilt from `game/engine/` with MSVC (`python -m tests.replay.build_engine <out>`, the first repository's compiler flags): 110,080
bytes like the original, 6 bytes differ (the build's time stamp and checksum). **It matches to the bit:** the stage-1 game with the
rebuilt library replays a network recording (Blood Run, 48,000 seat-frames) identical. Every other proof used the first repository's
own `qsim.dll`, copied to `data/carry/`.

## 6. Not what was asked

- **The long `step` (1,434 lines) and the set-up (`__init__`, 1,109) are not split into phases.** This is not what was asked: they
  moved whole into `game_step.py` and `game_setup.py`, because at every top-level statement boundary in the middle of `step` 20 to 52
  local variables are live (measured), so phases as functions would take and return 20 to 50 values each. The right split keeps a
  frame's values on one record (the frame's state as an object the phases read and write), which is a rewrite of every line, not a
  move: not done here.
- **Input groups not in 3.0c's list are still computed** (13 groups, 249 columns, and 92 columns of partly kept groups): the game
  builds its full 1,248-column list and takes the 907 by name. Cutting them changes the column layout, the list's source columns and
  the dead-input counts; not done.
- **62 functions (1,571 lines) the reference never calls are kept** (cut list, "Not cut, unsure"): they are reached through tests the
  folding could not decide (instance values, names that stay settings).
- **The settings' descriptions are drafted from the code's own notes** ("(code's note)", clipped at 150 characters) with a unit by the
  name's ending, not rewritten one by one in plain words, except the per-player block (64 values: eyes, hand, keys), written by hand.
  The file's grouping and values are as asked; the wording of the other 290 is not.
- **aim6 and aim7's remnants stay** (four settings read only to be range-checked, two state arrays only zeroed): their cut changes the
  saved moments' contents, so the full-state proof cannot pass by construction (cut list).
- **Stage 3 cut by settings through tools, not group by group by hand**: two groups (A: the folds; B: the bookkeeping, the literals,
  the dead definitions), each proven and committed. The cut list names every fold's setting and every removed definition.
- **Stage 2's commit message says "533 names and 33 more"**: the file held 532 values in all, 33 of them the trainer's. The report's
  numbers are the file's.
- **Stage 0's reference is short**: 20 recordings of 75 s each, not whole games end to end. A game's start and end, overtime, the
  pros' starts, explosions, dropped weapons and respawns are reached (their code runs in the reference); late starts and set moments
  are not. Rare events were not counted one by one.
- **Stages 1, 2 and 3A were proven on the 10 random recordings only** (the network recordings were still being made; stage 1 also on
  one network recording with the rebuilt engine); group B on 14; the final game on all 20.

## 7. Old code that does not do what its name says

- The game is not the same game under another numpy / scipy (section "How to run"): the nav fields' nearest-point answers change, and
  with them the movement network's inputs. Training, the checks and the server must run the same versions, or the server's inputs
  differ from training's (for stage 9).

- `duel_env_ffa.py` (the "group" module) keeps state between two games built in one process: a second map built in the same process
  replays differently from the first (found in stage 1: Cure, built after four other maps in one process, differed from its first
  frame; alone, identical). The engine's library keeps its parameters between worlds ("the library keeps these between worlds of one
  process"). So every replay runs one game a process.
- `_pvs_key` (hearing's cache key) holds `id()` of the state array: a value no two processes share (so a state's hash differs there).
- `EDGE_PAY` / `COVER_PAY`: the code asked whether the run *named* them (`"EDGE_PAY" in os.environ`), not their value. With every value
  given, the question has no meaning; dropped (3.0c names neither: no change).
- `JE_ON` ("JUMP_EVERY's machinery is on") meant "JUMP_EVERY was given at all", not its value.
- The trainer's worker builds every game with `close_p=1.0` (the share of spawns placed near the enemy) and its curriculum sets 0 a
  moment later, so the spawns drawn during the build use 1.0. Kept as the setting CLOSE_P_FIRST = 1.0, so the game is what 3.0c
  played (whether those spawns survive the first frame's new rounds was not read).

## 8. Kept for the teacher only

The inputs of list 30c made from data the plan does not keep (the pros' holding places, the pros' places, the pros' jumps, the old
movement network) and their files: the table in the cut list, "Kept for the teacher only".

## 9. What waits for tomorrow (heavy load)

- Whole-game references (24,000 frames a game) on every map, and more seeds: the light budget gave 75 s a recording.
- The network references take about 47 minutes each on these cores (the CPU network is the cost, not the game).

## 10. Files outside git

All under the main checkout's `data/` (git-ignored), nothing else:

- `data/carry/ref_src/`: the first repository at 47f2017 (git archive), with `sim/qsim.dll`, `data/maps/`, `data/sim_runs/legs_30a.npz`,
  `data/sim_runs/judge/judge_v060_wpn.npz` copied in (to run the reference).
- `data/carry/ref_inputs/`: 3.0c's `live_checks.json`, `live_settings.env`, `policy_start_30c.pt` (copies).
- `data/carry/rec/`: the 20 reference recordings (`r_<map>.npz`, `n_<map>.npz`), their logs, coverage and file-open logs, and the
  first probes (`probe.npz`, `probe_net.npz`).
- `data/carry/proof/`: every proof's log, report and work folder (stage1, stage2, stage3a, stage3b, stage4), the stage-3 tools' logs.
- `data/carry/qsim.dll` (the first repository's library), `data/carry/engine_build/` (the rebuilt one and its objects).
- `data/carry/stage1_tree/` (the stage-1 commit, unpacked, for the engine check), `data/carry/unneeded/` (`ways.py`, `space.py`:
  copied at first, never imported under 3.0c, moved out).
- `data/game/repo/` (192 data files the game opens, listed with their hashes in `game/DATA_FILES.tsv`).

## After stage 4: parts A and B (the owner's word, 2026-12-06)

### A. The interpreter is pinned (`d52423d`)
`settings/interpreter.toml` names Python 3.12.7, numpy 2.0.2, scipy 1.13.1 (3.0c's Anaconda). The settings loader refuses to load, and
so to build a game, under any other, naming each difference; `tests/replay` makes the same check before it starts (exit 2) and has
no override. Shown refusing under Python 3.13.7 / numpy 2.2.6 / scipy 1.16.1. Proof: 6 recordings (3 random, 3 network, 288,000
seat-frames) identical.

### B. The inputs nothing uses, cut (the commit after part A)
The game builds list 30c's 907 inputs, in the list's order, and nothing else; the wrapper is gone (cut list, "Part B"). 28
definitions (791 lines) that fed only the cut columns, 8 attributes of the game's state, aim6 and aim7's remnants (4 settings, 2 state
arrays) are out. Settings 354 -> 344. game/*.py 17,848 -> 16,992 lines.

Proof: all 20 recordings (960,000 seat-frames): the 907 inputs, the pay, the done flags and the movement network's inputs identical on
every frame (largest difference 0.0); every attribute of the game's state that both games hold identical, the attributes that are gone
listed by name (10: `_in_step`, `_rf_known0`, `emg_links`, `emg_ok`, `emg_pt`, `emg_tick`, `ffa_hist`, `pf_lists`, `h6`, `h7`, each
justified in the cut list); the saved moments compared by name against the game before B (part A's commit, replayed alongside):
1,085,350 entries compared, none differs; the arrays only the game before held: `_rf_known0`, `emg_ok`, `emg_pt`, `h6`, `h7`. Speed on one core: Blood Run, network recording, 1,500 frames, 16 seats, two runs each: before 59.6 and 65.2 frames a second, after 66.1 and 64.9 (no loss).

### Corrections to two commit messages (history is not rewritten)
- Stage 2's (`d3304f0`) says "533 names and 33 more": the file held 532 values in all, 33 of them the trainer's.
- Stage 4's (`597242a`) says the per-player block gets "plain descriptions": 64 were written by hand; the drift values' (since cut)
  and two lead values' wording was not checked against the code.

## Part 1: the input cut finished (the owner's word, 2026-12-06)

What was cut and why: the cut list, "Part 1". 1a: the ten partly kept input blocks make only list 30c's columns (the 92 others are
not computed; `dd9e0b7`). 1b: 32 of the 80 functions no replay reaches are cut with what only they used, 48 stay with their reasons
(`33866f9` to `8be2d3d`; the 1b reading and cuts were done by a second worker from this one's brief); then the cut parts' zero counters
in `stats` (the commit with this text).

**Proof** (`data/carry/proof/part1*`): all 20 recordings, 960,000 seat-frames, 3,000 frames each:
- the 907 inputs, the pay, the done flags and the movement network's inputs identical on every frame: largest difference 0.0;
- every attribute of the game's state compared by name with the reference: none differs except the six narrowed on purpose
  (`up_dirs`, `long_dirs`, `_ud_ang`, `_ld_ang`, `evd_hist`, `stats`); those are proven against the game before part 1 (part B's
  commit, `data/carry/partB_tree`, replayed alongside with each attribute put through `tests/replay/narrowed.py`): 360,120
  attribute-frames, none differs (`compare_watch.py`; the game before differs from the reference only in `mom_bank`, part B's known
  change). Attributes the game no longer has: 98 (10 from part B, `v02_big` from 1a, 87 from 1b; listed in the cut list's 1b
  section and `part1.json`);
- the saved moments compared by name with part B's game (`partB_moments_new`): 1,073,555 entries compared, none differs; the
  per-seat arrays gone with the cut parts listed (`part1_moments.log`).

**Sizes:** game/*.py 16,992 -> 15,243 lines (31 files); settings 344 -> 306; the longest functions: `step` 1,346, `__init__` 1,031,
`observe` 226, `_order_feat` 219, `_raim` 136.

**A new proof tool.** A change that narrows a state attribute on purpose (a table or a buffer that held columns nothing reads) cannot
match the reference's hash. `tests/replay/narrowed.py` names each such attribute with the function from the old value to the new;
`play.py --watch <folder>` dumps their hashes a frame, `--project` (on the game before, `--game-root`) puts the old values through
the function first, and `compare_watch.py` compares the two. play.py lists a narrowed attribute as "narrowed on purpose" instead of
failing it; its proof is the comparison.

**Not what was asked / left:**
- The moment bank (`mom_bank` and its saving) is kept although nothing in 3.0c's game reads it any more (it fed only the mid-game
  and spawn starts, cut in 1b); its counters share `stats["moments"]` with the whole games' results. Not cut.
- The rail drill is cut although RDRILL is on the "training and checks differ" list: what made it unreachable is RDRILL_P 0 (not on
  the list; the checks leave it at 0). A carried trainer must not read `env.rdr_m` / `env.rdr_on`.
- The code's notes above some constants still describe the cut columns (N_ES, the v02 blocks' layout, N_V15's legs inputs) and the
  cut starts (the moment constants in game_base2.py): part 2's declarations replace the input notes.
- Kept with no caller in the game and no setting behind them (the rule cuts only what a zero setting makes unreachable): the old
  movement network's own simulator in movement_env.py, input_list's build tools, win_judge's fitting tools, three small helpers.
- New folder outside git: `data/carry/partB_tree/` (part B's commit, git archive, the game before part 1 for the comparison);
  `data/carry/proof/part1*`.

## After part 1: the moment bank cut, the frame's record, the inputs named (the owner's word, 2026-12-06)

The owner: "rather just rely on column order they should probably be named and grouped"; "The network that will receive the meld
should have it done right, we only need to keep the old order for the teacher"; "We should only be doing the things we need to,
anything that is never used can go". The proof of each step compares two things: the recordings (inputs, pay, done flags, the
movement network's inputs), and the whole state, attribute by attribute and frame by frame, against part 1's game (`9f4996a`,
`git archive` in `data/carry/tree_9f4996a`) replayed alongside (`play.py --states`, `--project` on the game before with
`narrowed.py`'s SINCE_PART1, `compare_states.py`; `_pvs_key`, a per-process cache key, is not compared).

**Step 0, the moment bank (`0e7b045`).** Cut (the cut list, "The moment bank"). 6 recordings: identical to the recordings;
13,082,993 attribute-frames against part 1's game, none differs; gone: `g_snap`, `mom_bank`, `mom_n`; `stats` loses "moments".

**Step 1, the frame's record (`56dcbfb`).** observe() makes a `Frame` once (game/game_inputs.py: 23 fields, each with a one-line
note) and every input function takes it instead of arguments. 6 recordings: identical; 13,082,993 attribute-frames, none differs.

**Step 2, the inputs declared by name and group (`7017dc7`).**
- `game/inputs_declared.py`: 44 groups, 907 inputs. A group is what the inputs are about (list 30c's topical groups; the run-era
  names made plain, table below). Each input: name, what it holds (written from the computing code), unit, range, sense (sight,
  hearing, own state, memory, map knowledge, or truth), whether it is made from the pros' data, and its average and spread
  "measured by 3.0c's start network" (its running statistics, 11.2 billion frames). The text of the 907 rows was read from the
  code by a sub-worker under this worker's brief (every row "checked": yes); this worker checked the columns' order by the proof
  and spot-checked four rows against the code.
- One function a group (`_in_<group>`, the frame's record in, the block [seats, inputs] out, in the declared order):
  `game/inputs_groups.py` for the groups the old blocks were taken apart into; the one-group old blocks keep their file under the
  group's name; the teacher's three groups in `game/inputs_teacher_only.py`. observe() calls them in the declarations' order and
  returns `{group: block}`; step() returns the same. His belief of the enemy is brought up to the frame by `_v02_update` just
  before the first group that reads it (where the old order had it).
- `game/input_layout.py` and `game/input_list.py` are gone: nothing in game/ indexes a flat row. The saved moment keeps its inputs
  by group (`_moment_take` / `_moment_set`; **a carried trainer's frozen-moment branch must pass the named groups**).
- The teacher's statement, `teacher/inputs_30c.py`: list 30c's 907 in its order by declared names, its own names beside, N_BRAIN 691,
  N_HANDS 903, and the flattening. Only tests/replay imports it. `tests/test_inputs_declared.py` (every input in one group, one
  function a group, teacher-only groups in their module, the statement's 907 names all declared, none undeclared, no declared
  input left out): all pass.
- No state attribute changed shape: the reaction-delay lines keep their keys and their arrays.

Old group -> new group: v02 game -> game left and his noise; v02 position -> his place on the map; v02 believed -> what he knows of
the enemy; v02 items -> since he took each item; v02 places -> blind-shot places; b2 holds -> holding places; b3 ways -> ways;
v031 enemy stack -> enemy stack; v036 rocket aim -> rocket aim; b12 small items -> small items; b20d dodge -> dodge; b22b fight ->
fight options; b17b timers -> yellow armor timers; b22c ahead -> where the brain expects the enemy; b24h sight -> sight rays, close
walls and cover; b24h splash -> splash places; b30c fingers -> keys held and waits. The 27 others keep their names. 60 inputs are
renamed (list 30c's names stand beside them in the teacher's statement): the "24h" in the 30 sight rays' names, "lava" -> "lava or
slime" (16), "bullet, rail or lightning line" -> "rail or lightning line" (3: no bullet line is recorded), the damage inputs say
"own splash included" (3), and 8 more wordings.

**Proof of step 2 on all 20 recordings** (`data/carry/proof/inputs_named/all*`): 960,000 seat-frames, 3,000 frames each: the
teacher's statement, flattened, equals the recorded 907 inputs on every frame (largest difference 0.0); the pay, the done flags and
the movement network's inputs identical (0.0); against part 1's game replayed alongside: 43,602,996 attribute-frames, none differs;
attributes only the game before holds: `g_snap`, `mom_bank`, `mom_n` (step 0). Part 1's game itself differs from the recordings only
in `mom_bank` (part B's known change). **Speed** on one core (Blood Run, network recording, 1,500 frames, 16 seats, `tests.replay.speed`,
nothing else of this worker's running): part 1's game 60.8 and 59.0 frames a second, the named groups 62.6 and 62.4 (no loss).

**Sizes:** game/*.py 32 files, 16,062 lines (15,243 before, +1,034 for the declarations); settings 306; 44 groups, 907 declared
inputs, 133 of them the teacher's (jump ahead 5, blind-shot places 72, holding places 56); the longest functions: `step` 1,346,
`__init__` 1,031, `_order_feat` 219, `observe` 137 (226 before), `_in_rocket_aim` 137.

**Found while declaring (from the code; nothing changed):**
- No input is marked "truth". Borderline: "made a noise near a believed enemy" tests the enemy's place of this frame, not delayed
  (`note_noise`: up to about 125 ms early); every enemy death is known to him (`note_death`, as the game's frag message tells it).
- Constant by the code: the seven "ways" (the function returns zeros before computing), "hearing: coming or going" (`hear` stores
  a closing speed of 0), "ammo: gauntlet". None has zero variance in 3.0c's saved statistics: the ways and the gauntlet's ammo show
  mean 0 and variance 1.0 (a placeholder, not a measurement), "coming or going" mean 0 and variance 0.68 (a question about how those
  statistics were gathered, not about the game).
- Made from the pros' data outside the three teacher groups: "his place on the map" (8 of its 9: the pros' cell numbers and the
  share of the pros' blind-shot places in clear line), the intention's way when his target is a pros' holding place, the routes on
  the maps whose ways include the pros' jumps (JUMP_OPEN), the fight options' cut-off and angle points (the holding places) and the
  fight network's scores.
- Old code that does not do what its name said: the damage he dealt (enemy, hits, what he knows of the enemy) includes his own
  splash on himself (`dmg_life += dealt`, `dealt` sums `st["by"]` with (i, i)); the "bullet, rail or lightning line" holds rail and
  lightning only; "a small health or armor came back" is any item but the mega, the red armor and the weapons; "enemy has the mega /
  red armor" is set when the pickup is heard only.

**Not what was asked:**
- Step 2 was not committed group by group: the old blocks shared side effects in a fixed order (the enemy's last velocity before
  the belief, the belief before the rocket aim and the cover rays, the rocket aim before the splash places), so taking any one apart
  meant taking all of them apart. It went in as one change, proven on 6 recordings, then on all 20.
- `stats["moments"]` is cut whole, not kept "for what the whole games' results need": none of its columns counted anything of the
  whole games (cut list).
- Two groups keep content that makes a named block awkward, unchanged: "small items" (8 slots of 13, and the last slot's first
  column "holds a place": 105 inputs), and "what he knows of the enemy", whose four believed-place inputs sit last because list 30c
  put them at its end (they are its tail, read by no first layer).
- "his place on the map" and the intention are made partly from the pros' data but are not marked teacher-only (the brief named
  the three groups that are); the fight options too.
- The trainer's interface changed: observe() and step() return named groups; `INPUT_NAMES`, `N_BRAIN`, `N_HANDS`, `OBS_DIM` left
  the game's module (N_BRAIN and N_HANDS are in the teacher's statement). A carried trainer flattens with `teacher/inputs_30c.py`.

**Folders outside git:** `data/carry/tree_9f4996a/` (part 1's game, git archive), `data/carry/proof/inputs_named/`.
