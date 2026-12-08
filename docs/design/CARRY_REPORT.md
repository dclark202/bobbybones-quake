# The carry, stages 0 to 4: the report

> **2026-12-08, read this first.** The evidence this report cites under `data/carry/proof/` (`w038`, `w039`, `w045`, `w059`, `d30i`, `phases`, `inputs_named`, `part1` and the rest of that folder) was deleted on 2026-12-08 (`WORKLOG.csv` W-068): the cited files no longer exist. The proof tools it tells a reader to run were removed from the repository in the clean-up of the same day and are in git history only: `tests/replay/`'s `record.py`, `record_all.py`, `speed.py`, `build_engine.py` (the engine builds with `game/engine/build.bat`), `coverage_report.py`, `compare_*.py`, the cutting tools, and `tools/carry_proofs/` (once `teacher/proof/`, `checks/proof/`, `teacher/train/proof/`). What still runs: `python -m tests.replay <recording>` and `python -m tests.d30.replay_30c <recording>` (the replay, `tests/replay/play.py`, without its old options `--coverage`, `--moments`, `--watch`, `--states`, `--events`, `--project`, `--game-root`). The report itself is kept as the record of what was done.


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

## The set-up and step split into phases (the owner's word, 2026-12-06: "do it now")

`__init__` (1,031 lines) and `step` (1,346) are now short methods that call named phases in the order the code ran. Each phase is
the old lines **verbatim** (the same indentation, the same order), with a docstring: what it does, what it reads from the record,
what it hands on, and the attributes of the game it sets or changes (the last two lists made from the code). A phase lives in the
part file it belongs to. The split was made by a tool (scratchpad, not in git: `split_fn.py` with `plan_setup.py` and
`plan_step.py`): it cuts the method at given top-level statements, works out which of the method's names cross from one phase to
a later one (a value read where it may not yet be set in the phase), puts those on a record, and checks with Python's `symtable`
that no phase reads one of the old method's names as a global.

**The records.** A phase unpacks what it reads at its top (`a, b = rec.x, rec.y`) and writes back what a later phase reads at its
end; the code between is the old code under its old names. A value a phase sets only under a condition is unpacked first too, so
its value from before (or None) stands as it did. Neither record is kept on the game.
- `SetUp` (game/game_setup.py), 17 fields: the constructor's 11 arguments, and `group_size` (G), `map_name`, `trigger_spots`,
  `open_jumps`, `seats` (n), `seats2` (nn2).
- `StepRecord` (game/game_step.py), 48 fields, each with a note giving the code's name: actions, act, seat_ids, n_seats, policy,
  in_run, seat_kind, intent_before, intent_done_before, pitch_turn, yaw_turn, fire, duck_at_start, duck_before, jerk, moves,
  waiting, state_before, switched, walk, state_sub1, yaw_sub1, state, fall_dmg, fallers, pay_game (r_long), reward,
  damage_book (st), target_state, target_duck, shots_out, shots_weapon, shots_first_sub, attacker, kill_weapon, way_left (phi),
  way_gained (gain), has_target, item_soon, way_pays, way_pay_now, round_over (m25_done), dead, died, done, events, fell_out,
  info. Named `StepRecord`, not an extension of `Frame` (the inputs' record): they live and die at different points of a frame.

**The set-up's phases, in order** (file, lines with docstring and unpacking):

| phase | file | lines | what it does |
|---|---|---|---|
| `_setup_seats` | game_setup.py | 28 | matches, players, groups; what each knows of the others |
| `_setup_engine` | game_setup.py | 27 | the engine's world and settings, lava clock, visibility data, respawn clocks |
| `_setup_rounds_and_scripts` | game_setup.py | 83 | random streams, the constructor's settings, delays, round kinds, scripted players |
| `_setup_map_tables` | game_setup.py | 55 | crouch, score, sounds; the map's tables; round clock; wall and floor rays |
| `_setup_items` | game_setup.py | 64 | items, drops, the map's weapons, small items' places, teleporters, pads |
| `_setup_sight_rays_and_cells` | game_senses.py | 25 | sight rays' directions, map bounds and cells, respawn-sound clocks |
| `_setup_senses_and_memory` | game_senses.py | 52 | sight error, flinch, memory of items and enemy, life clocks, hearing |
| `_setup_targets_and_instructions` | game_targets.py | 128 | intention, keep choice, orders, fight options, near misses, instructions |
| `_setup_routes` | game_setup.py | 72 | the route field from the nav file |
| `_setup_holding_places` | game_targets.py | 44 | holding places as targets; the order maps |
| `_setup_runs_and_legs` | game_jumps.py | 74 | jump runs' state, run targets, blind-shot places, legs' switch, open jumps |
| `_setup_jump_ways` | game_jumps.py | 141 | the pros' jumps: ways, tries, start spots |
| `_setup_rocket_jumps` | game_jumps.py | 68 | rocket jump runs and RJ_OPEN's ways |
| `_setup_ways_and_fingers` | game_setup.py | 67 | rocket jump labels, sets of ways, shot scarcity, focus, fingers' keys, pain, zoom |
| `_setup_movement_network` | game_legs.py | 45 | the movement goals' field and the legs' network |
| `_setup_bodies` | game_setup.py | 45 | view, mouse, health, armor, weapons, ammo, projectiles |
| `_setup_counters` | game_setup.py | 82 | the statistics' counters |
| `_setup_hand_and_hops` | game_hand.py | 46 | the hand's weapon table and state, hop pay, jump-every |
| `_setup_pay_parts_and_first_spawns` | game_setup.py | 37 | the game's pay, the parts' own set-up, the first spawns |

**step's phases, in order:**

| phase | file | lines | what it does |
|---|---|---|---|
| `_step_take_actions` | game_keys.py | 35 | the actions: keep column, scripted and legs' seats, fingers' limits |
| `_step_target` | game_targets.py | 51 | the intention's rule, openings, the head's target (intend), counters |
| `_step_keys_mouse_and_weapon` | game_hand.py | 63 | movement keys, fire, the mouse with the hand's limits and noise, the weapon key |
| `_step_move` | game_step.py | 55 | the engine's substeps; jump held, landings, crouch under a ceiling, yaw |
| `_step_costs_sounds_and_counters` | game_pay.py | 99 | jerk cost, sound clocks, jumps and teleports heard, fall damage worked out, switch and blind-fire costs, counters, movement rounds' pay |
| `_step_telefrags_falls_lava` | game_weapons.py | 42 | the damage book begins: telefrags, falls, lava and slime |
| `_step_trigger` | game_weapons.py | 73 | reloads, empty gun, fire toggle, ammo, blind rockets, which shots leave, noise heard |
| `_step_shots` | game_weapons.py | 143 | projectiles launched, pellets, instant traces and hits, knockback |
| `_step_projectiles` | game_weapons.py | 60 | projectiles fly, explode, bounce, time out |
| `_step_damage_pay` | game_pay.py | 90 | pain sounds, damage per member, damage pay, near misses, contest, rail, high hits, flinch, feedback |
| `_step_items` | game_step.py | 173 | respawn clocks, items back, pickups and their pay |
| `_step_item_decay_and_seek` | game_pay.py | 46 | health and armor above 100 tick down; item-seek pay |
| `_step_way_pay` | game_targets.py | 122 | the way to his target pays; trips given up; pace and speed pay |
| `_step_run_pay` | game_jumps.py | 102 | item runs and jump runs |
| `_step_stack_and_drops` | game_pay.py | 37 | stack pay, dropped weapons |
| `_step_respawns_and_deaths` | game_rounds.py | 101 | respawns, deaths and frags, fallen out of the map |
| `_step_round_ends` | game_rounds.py | 123 | round and game clocks, rounds that end and begin |
| `_step_sight_and_hearing` | game_senses.py | 67 | sight and hearing of every other member, the enemy attended to |
| `_step_finish` | game_step.py | 38 | pre-aim pay, the books into info, hand counters, truth labels, the inputs; returns |

`__init__` is now 27 lines, `step` 25.

**The one line that is not the old code:** `_step_way_pay` and `_step_run_pay` were one block under `if self.route is not None:`
(205 lines); `_step_run_pay` repeats the condition at its top. `self.route` is set only in the set-up, so the second test gives
the first's answer. One crossing name was proven not to cross and is left off the record: `u_` in `_step_run_pay` is read only
under `JUMP_OVER_ANY >= 3`, after it is set under `>= 2` in the same block (the tool's flow test cannot see that the two
conditions nest).

**Left whole:** `_order_feat` (game_targets.py, 219 lines): it fills one table (X, P, C) block by block through a closure, `fill`,
that reads ten of its locals; split, every piece would take those ten and the closure with them. No other function is over 200.

**Proof.** The game before is `8bbdfc3`, `git archive` in `data/carry/tree_8bbdfc3`, replayed alongside on the same recordings
(`--states`), compared with `compare_states.py` (logs in `data/carry/proof/phases/`).
- Set-up (`4f291fd`), 6 recordings (r_aerowalk, r_bloodrun, r_hektik, n_campgrounds, n_cure, n_toxicity; `setup2.log`): 288,000
  seat-frames identical to the recordings (largest difference inputs 0.0, pay 0.0, movement network's inputs 0.0; the done flags
  equal); 13,082,993 attribute-frames against the game before, none differs, none gone, none added.
- step, first ten phases (`f12355d`; `stepA.log`): the same, 13,082,993 attribute-frames, none differs, gone or added.
- step, the rest (`e11d07f`; `stepB.log`): the same.
- All 20 recordings at the end (`all.log`, `all_states.log`): 960,000 seat-frames, 3,000 frames each, identical to the
  recordings (the teacher's statement flattened equals the recorded 907 inputs, largest difference 0.0; pay, done flags and the
  movement network's inputs 0.0); 43,602,996 attribute-frames against the game before, none differs, none gone, none added.
- Speed on one core (Blood Run, network recording, 1,500 frames, 16 seats, `tests.replay.speed`, nothing else of this worker's
  running; `speed.log`): the game before 64.6 and 65.3 frames a second, after 62.9 and 65.9 (no loss beyond run-to-run spread).

**Sizes:** game/*.py 32 files, 16,566 lines (16,062 before: +504, the docstrings, unpacking lines and the two records); the
longest functions: `_order_feat` 219, `_step_items` 173, `_step_shots` 143, `_setup_jump_ways` 141, `_in_rocket_aim` 137,
`observe` 137.

**Found while splitting (old code, nothing changed):**
- Dead stores kept as they were: `sm` is computed twice (the first, `np.abs(cmd) <= 1.0`, is overwritten on the next line, now in
  `_step_keys_mouse_and_weapon`); `heard` is computed twice (the first rule, by the enemy's speed over 250, is overwritten by
  HEAR_FIX's, in `_step_sight_and_hearing`); `prev_nc`, `wy_` (always None), `took_f`, `_nn_spd` in step; `self.vel_frames`,
  `self.pvs`, `self.je_rng` set twice in the set-up.
- `assert not False or self.hand_tab is not None` (the set-up, `_setup_hand_and_hops`) checks nothing: it always passes.
- Names that do not say what they hold: `m25_done` (the move-25 courses' "done") starts the frame's done flags of every round
  (`done = m25_done`); `human` is the seats a network plays (script 0), not people; `hs_duck0` and `was_duck` are two copies of the
  same crouch taken on the same line pair.

**Not what was asked:**
- step's split went in as three commits (the set-up, step's first ten phases with the rest as one temporary phase
  `_step_rest_of_frame`, then the rest), each proven on 6 recordings; the temporary phase exists only in `f12355d`.
- The record's fields are unpacked into the old local names at each phase's top, not read as `rec.x` through the code: the old
  lines stay verbatim, which is what makes the split provable line by line; a phase's first lines say what it reads.
- `way_left` (phi) and `way_gained` (gain) are handed through more phases than read them: the movement rounds, the pickups and
  the item seek each set them under a condition of their own, and the tool keeps a value from before wherever a phase may not set
  it. Never read stale (the way pay sets both before the run pay reads them), but a reader sees them pass through.

**Folders outside git:** `data/carry/tree_8bbdfc3/` (the game before), `data/carry/proof/phases/`; and, by a fault in a script of
this worker's, `data/carry/proof/phases${T}.json` and `data/carry/proof/phases${T}_work/` (a first try's reports, written under a
name with an unexpanded variable; left, not deleted).

## W-038: whole-game recordings, and the game's functions in plain names (2026-12-07)

### Part 1: whole-game reference recordings

Ten recordings, one a map (`data/carry/rec_whole/w_<map>.npz`), made by the first repository's own trainer worker at `47f2017`
(the reference game, 3.0c's round mix) with 3.0c's end network (update 145) in all 16 seats (the checks' numpy player, on the
CPU). Each one is 40,000 frames (1,000 s), 8 matches and 16 seats, so 640,000 seat-frames a map and 6,400,000 in all. Seeds 101 to
110 in the order bloodrun, aerowalk, lostworld, sinister, furiousheights, battleforged, campgrounds, hektik, toxicity, cure.

**Replayed on the game before (01790e2)** (logs `data/carry/proof/w038/part1a.log` to `part1f2.log`): on all ten maps, the 907
inputs, the pay, the done flags and the movement network's inputs are identical on every frame (largest difference 0.0). Every
state attribute the reference also holds hashes alike on 9 of the 10 maps. On Hektik, in 2 of 14 replays of the same code, one
attribute, `pvs`, hashed differently on its six hashed frames 17,099 to 17,599 and alike again from 17,699; the other 12 replays
(with and without coverage and events, to 17,100, 17,200 and 17,700 frames) were identical. The cause is a fault of the old game,
not of the carry. `_hear_ok`'s once-a-frame cache key holds `id(self.state)`. When Python reuses the old state array's memory for
the new one, and every position and crouch is unchanged, the clusters are not asked for again. So the PVS's leaf memo (`pvs._memo`,
a pure cache of point -> leaf, cleared at 4,096 entries) fills a different number of times and clears at another frame. What it
returns is the same either way: no input, pay or other attribute differs. This is the same reason `_pvs_key` is already left out
of the comparison. The proof was not changed for it. Probes: `pvsprobe*`, `leaves_*.txt`, `rehek_*`, `p3_*` in the same folder.

**What happened in them** (from `--events`; the final game's events are equal to these on all ten maps). "Whole games ended" and
"begun" are the game's own counters, `stats["games"][0]` and `[15]`; the last one counts whole games and late rounds begun.

| map | deaths | teleports | pickups | most taken | shots rl / lg / rg / sg / gl / pg / mg | whole games ended | late rounds ended | begun | overtime |
|---|---|---|---|---|---|---|---|---|---|
| aerowalk | 600 | 1,086 | 3,429 | rl 699, lg 542, rg 469 | 698 / 42,486 / 41 / 180 / 4 / 0 / 2,830 | 10 | 0 | 16 | 2 |
| battleforged | 339 | 622 | 2,289 | lg 506, health 5 497, rl 266 | 377 / 31,071 / 24 / 0 / 1 / 119 / 857 | 8 | 0 | 13 | 0 |
| bloodrun | 383 | 619 | 2,584 | armor 5 486, lg 436, YA 389 | 787 / 34,803 / 16 / 0 / 3 / 1,085 / 1,372 | 8 | 0 | 12 | 1 |
| campgrounds | 421 | 0 | 2,029 | lg 613, RA 197, YA 174 | 227 / 35,298 / 3 / 140 / 0 / 303 / 2,056 | 7 | 0 | 12 | 0 |
| cure | 349 | 721 | 2,970 | armor 5 720, lg 424, health 5 418 | 651 / 30,430 / 1 / 40 / 0 / 45 / 905 | 10 | 0 | 17 | 1 |
| furiousheights | 306 | 802 | 1,819 | YA 396, rl 291, lg 280 | 711 / 26,010 / 4 / 100 / 1 / 2,517 / 1,905 | 8 | 0 | 13 | 2 |
| hektik | 465 | 1,029 | 2,975 | lg 575, armor 5 451, rl 330 | 798 / 41,334 / 43 / 160 / 5 / 34 / 2,265 | 12 | 0 | 18 | 1 |
| lostworld | 257 | 361 | 1,642 | YA 428, lg 375, RA 197 | 162 / 27,578 / 0 / 60 / 1 / 60 / 1,753 | 9 | 0 | 13 | 2 |
| sinister | 301 | 687 | 1,834 | lg 466, YA 366, rl 206 | 333 / 33,330 / 13 / 60 / 0 / 4 / 1,790 | 10 | 0 | 16 | 0 |
| toxicity | 362 | 916 | 2,708 | lg 575, YA 474, rl 445 | 470 / 43,585 / 4 / 0 / 0 / 138 / 1,026 | 9 | 0 | 15 | 2 |

(Pickups are taken from `item_up` going from up to down. Teleports are a move of over 100 units in one frame within one life that
ends within 150 units of a teleporter's exit. Campgrounds has no teleporter.)

**Coverage** of the final game by the 10 whole-game recordings and the 20 old ones together: 10,945 of 13,196 executable lines,
82.9%. The game before reaches 10,415 of 12,519 lines, 83.2%, on the same recordings. Per file (the final game):

| file | lines run | of | share |
|---|---|---|---|
| duel_env_ffa.py | 59 | 60 | 98.3% |
| fastnp.py | 18 | 21 | 85.7% |
| game_base1.py | 375 | 405 | 92.6% |
| game_base2.py | 242 | 252 | 96.0% |
| game_base3.py | 483 | 559 | 86.4% |
| game_drills.py | 39 | 172 | 22.7% |
| game_hand.py | 283 | 294 | 96.3% |
| game_inputs.py | 275 | 299 | 92.0% |
| game_inputs_belief.py | 140 | 158 | 88.6% |
| game_jumps.py | 484 | 840 | 57.6% |
| game_keys.py | 155 | 163 | 95.1% |
| game_legs.py | 184 | 268 | 68.7% |
| game_pay.py | 789 | 954 | 82.7% |
| game_rounds.py | 534 | 729 | 73.3% |
| game_scripted.py | 44 | 306 | 14.4% |
| game_senses.py | 999 | 1,037 | 96.3% |
| game_setup.py | 629 | 674 | 93.3% |
| game_step.py | 269 | 286 | 94.1% |
| game_targets.py | 1,202 | 1,394 | 86.2% |
| game_truth.py | 437 | 449 | 97.3% |
| game_weapons.py | 752 | 777 | 96.8% |
| inputs_declared.py | 970 | 971 | 99.9% |
| inputs_groups.py | 630 | 696 | 90.5% |
| inputs_teacher_only.py | 54 | 56 | 96.4% |
| jump_links.py | 72 | 75 | 96.0% |
| movement_env.py | 269 | 685 | 39.3% |
| paths.py | 6 | 8 | 75.0% |
| pvs.py | 63 | 66 | 95.5% |
| qsim.py | 255 | 277 | 92.1% |
| rocket_jumps.py | 95 | 107 | 88.8% |
| win_judge.py | 108 | 126 | 85.7% |
| zonemap.py | 31 | 32 | 96.9% |

No recording reaches the drills, the scripted players, the jump runs, the movement-only rounds (`movement_env.py`) or the
non-game rounds' start. The lines never run, 367 ranges in 246 functions, are listed at the end of this section.

### Part 2: plain names inside the functions

**What changed** (commit `31277ee`). About 2,900 local names were renamed by a tool that refuses unless the function's syntax tree
equals the old one with the names replaced. Records' fields are read in place: `rec.x`, `su.x`, `F.x`. Functions were split where
they have parts: `_order_feat` into `OrderTable` and `_order_targets`, `_order_cut_off`, `_order_spam`, `_order_break_off`,
`_order_ways`, `_order_situation`; `_step_items` into `_items_respawn` and `_items_pickups`; `_step_shots` into
`_shot_projectile`, `_shot_pellets` and `_shot_instant`; `_setup_jump_ways` into `_jump_ways_for_free_jumps` and
`_stuck_start_tries`; `_jump_place` gained `_jump_draw`; `_step_run_pay` gained `_jump_run_step`; `_in_rocket_aim` was split into
`_rocket_aim_believed` and `_rocket_aim_in_view`; `observe` gained `_sight_error`; `_step_round_ends` gained `_round_begin`;
`_cb_frame` gained `_cb_pay_by_second`; `_fresh` gained `_fresh_weapons`. Leftovers were removed: `if True` and `(not False or
False)`, dead stores, never-read locals. Code that no setting reaches was removed:
- the `COMBAT & False` chain in `intend`;
- the loop over ways 2 and 3 in `_order_ways` (`Xw` is always None);
- the START_GUN block in `_fresh` (`gun_ = []`);
- the `elif heard.any()` in `_step_sight_and_hearing`, whose `if` had the same test, so its `rng.normal` never ran;
- the LEGS_KEYS_ADD block in `_legs_step` (`own_ = None`);
- the old projectile flight after `if True and len(alive[0])` in `_step_projectiles`;
- the `rs_ is not None` branch in `_rail` (it named an undefined `RS`);
- the lines after `return out` in `_in_ways`.

15 private attributes and 14 fields of the inputs' `Frame` were renamed (`tests/replay/renamed.py`: `_pm` ->
`_projectiles_beyond_two`, `_sm_e` -> `_enemy_as_seen`, `_a2_dang` -> `_aim_vs_world_deg`, ...). No old name is left anywhere in
the repository, no new name collides with an existing one, and no function reads a global that a static check cannot find, beyond the ones the old game read
already: `_wb_blend`, `_wb_on` and `_wsh_cut` read `WIN_*` and `FADE_V`, which no file assigns by name: they are put in the module's
names from the settings file when it loads (settings/game.toml holds `WIN_W = 0.0`), and `_wb_on`'s line that reads them runs in
the replays without error. `_rail`'s `RS`, read on a
dead branch, is gone.

**Proof.** The worker that built it snapshotted three intermediate trees: `data/carry/tree_gA` (game_targets, game_step,
game_keys, game_hand), `tree_gB` (+ game_setup, game_pay, game_drills, game_scripted) and `tree_gCDE` (+ the rest). They were taken
before the attribute rename. Each tree was replayed on the 20 old recordings with `--states` and compared by attribute with the
one before. All 20 were identical to the recordings: 960,000 seat-frames each time, largest difference 0.0 in the inputs, the pay
and the movement network's inputs, and the done flags equal.

| step | attribute-frames compared | differing | gone or added | log |
|---|---|---|---|---|
| 01790e2 -> gA | 43,602,996 | 0 | none | cmp_base_gA.log |
| gA -> gB | 43,602,996 | 0 | none | cmp_gA_gB.log |
| gB -> gCDE | 43,602,996 | 0 | none | cmp_gB_gCDE.log |
| gCDE -> final | 43,602,996 | 0 | none | cmp_gCDE_final.log |
| 01790e2 -> final | 43,602,996 | 0 | none | cmp_base_final.log |

The final game was also replayed on all ten whole-game recordings (`fW_work`, `fW3.log`): all IDENTICAL, 6,400,000 seat-frames,
largest difference 0.0. Every state attribute the reference holds hashes alike, under its old name for the renamed ones. Their
events are equal to the game before's on all ten maps. The intermediate trees were not replayed on the whole-game recordings (see
"Not as asked"). The declarations test (`tests/test_inputs_declared.py`) passes on the final game: "INPUTS DECLARED: ALL CHECKS
PASS".

The gCDE -> final step (the attribute and Frame renames and the notes) was also checked without the game. A syntax-tree comparison
that reads the renamed attributes under their old names finds every function equal. The only other change is the text of two
declared inputs' descriptions, which named `_sm_e` and `_raim_lip`.

**Repairs: none.** No replay differed and no reading found a changed computation.

**Hand edits no recording reaches, read side by side.** Every function was compared old against new with a syntax-tree tool
(scratchpad `astcmp.py`). Docstrings were dropped, record fields were read as names, and the local names were matched. Changes that
are not renames, and that sit on lines the replays did not run in either game, were read line by line against the old code. Each
of the following does the same computation as the old code:

| file | function (new lines) | what changed | verdict |
|---|---|---|---|
| game_inputs.py | `_sight_error` 242-259, 274 (PERCEPT_SPEED, the `known_world` default) | moved out of `observe`; dead store `cap_ = PERCEPT_SPEED_MAX` dropped; `(True and self.focus_on)` -> `self.focus_on` | same |
| game_inputs.py | `_in_ways` 378-384 | the 8 lines after `return out` dropped | same (zeros) |
| game_inputs_belief.py | `_rocket_aim_in_view` 120-138 (AIM5_LEAD) | moved; names | same |
| game_jumps.py | `_jump_draw` 114-137 | the jump's draw moved out of `_jump_place`, one `rng.choice` or `rng.integers` as before | same |
| game_jumps.py | `_jump_run_step` 925-1000 | the jump runs' block moved out of `_step_run_pay`; `reward`, `r_long`, `s`, `prev` read as the record's fields; the same in-place arrays | same |
| game_jumps.py | `_jump_ways_for_free_jumps` 684, 695, 701; `_stuck_start_tries` 719, 735 | loop `continue`s in moved loops | same |
| game_jumps.py | `_setup_rocket_jumps` 854 | module alias `RJ_` -> `RJM`, locals | same |
| game_pay.py | `_cb_pay_by_second` 369-401 | the contest's pay by the second moved out of `_cb_frame` | same |
| game_pay.py | `_step_costs_sounds_and_counters` 895-896, 932-933, 944-945 | `reward`, `r_long` -> `rec.reward`, `rec.pay_game` (the same arrays, changed in place) | same |
| game_rounds.py | `_round_begin` 771-843 | a non-game round's start moved out of `_step_round_ends`; `done` passed as `rec.done` (changed in place); the CONTEST_P append from its `True` return | same |
| game_rounds.py | `_step_respawns_and_deaths` 681-695 | `out` -> `rec.fell_out`, `died`, `events` as the record's fields | same |
| game_setup.py | `_fresh_weapons` 155-165, 184-194 | moved out of `_fresh`; the START_GUN block (`gun_ = []`) dropped | same |
| game_step.py | `_items_pickups` 210-342 (unreached branches) | moved out of `_step_items`; `(not False or False)` dropped | same |
| game_weapons.py | `_shot_projectile` 761 (`return` where no slot is free), 796, 822, 833; `_shot_pellets` 844, 864; `_shot_instant` 891, 909 | moved out of `_step_shots`; the old `if len(slot):` body then `continue` becomes `return` before it | same |
| game_hand.py | `_step_keys_mouse_and_weapon` 353-356 | `out_ is not None and out_.any()` -> `rec.waiting.any()` (`out_` is always an array) | same |
| game_keys.py | `_step_take_actions` 177-178, 191-195; `_fingers.act` 61-63 | `a` -> `rec.act`; `True and` dropped; names | same |
| game_drills.py | `_run_teach` 69, 71 | `True & ~np.isnan(...)` -> `~np.isnan(...)`; `if True and STACK_TEACH` | same |
| game_base3.py | `RouteField._grid` 956, 986 | names | same |
| game_legs.py | `_legs_step` (old 202, 208-213) | the LEGS_KEYS_ADD block dropped (`own_ = None`) | same |
| game_senses.py | `_step_sight_and_hearing` (old 1157-1158) | the `elif` with the `if`'s test dropped | same |
| game_weapons.py | `_rail` (old 137, 142-145); `_step_projectiles` (old 833-876) | dead branches dropped | same |
| game_targets.py | `intend` 922, 925 (old 852-856) | the COMBAT chain's stores dropped | same |
| inputs_groups.py | `_in_enemy` 74-106; `_in_lead` 209-221; `_in_his_place_on_the_map` 588 | names (`known_a_hs` -> `hitscan_aim`, `ov_v` -> `enemy_vel_led`); `* visible` -> `* F.visible.astype(np.float32)` (the same product: a bool is 1.0 or 0.0) | same |

None was restored.

**Speed on one core** (`tests.replay.speed`, Blood Run, network recording, 1,500 frames, 16 seats; another worker's trainer was
running on the machine; `speed.log`): before 67.6 and 61.2 frames a second, after 64.2 and 63.9. That is no change beyond the
spread from run to run.

**Size.** game/*.py: 17,717 lines (16,566 before: +1,151, the new functions' docstrings and the formatter's broken lines); 468
functions (445). The ten longest now: `_items_pickups` 159, `RouteField.__init__` 138, `_aware_log` 129, `observe` 128,
`_setup_targets_and_instructions` 127, `intend` 121, `MoveEnv.__init__` 120, `_step_costs_sounds_and_counters` 120,
`MoveEnv.step` 113, `_script_actions` 108. Before: `_order_feat` 219, `_step_items` 173, `_step_shots` 143, `_setup_jump_ways` 141,
`_in_rocket_aim` 137, `observe` 137.

**Names.** Over every function, locals that are one or two letters (other than i, j and k), end in `_`, or hold a digit: 3,268 of
5,331 before, 1,231 of 5,178 now. The most left: `_aim2_err` 23, `win_judge.items_term` 19, `_cmb_arrive` 19, `_teach_update` 17,
`_near_miss` 16, `_fg_rows` 16. In a sample of 20 functions of 25 lines or more, read for this: 12 have no short or cryptic local;
the record parameters `rec`, `su` and `F` stand for the step's record, the set-up's record and the inputs' frame. Untouched or
nearly untouched: `_cmb_arrive` (`arr_`, `cnt_`, `dxy_`, `oa_`, `spa_`), `_open_init` (`c_`, `it_`, `q_`, `v_`) and
`movement_env.arrive_points` (`fh`, `fr`, `hf`, `p_`, `st`). Before -> after: `known_a_hs` -> `hitscan_aim`, `ld5_` ->
`aim5_lead_share`, `tin` / `tout` -> `tele_entrances` / `tele_exits`, `d` (the Dijkstra seconds) -> `secs`, `kd` -> `kind` (the
round's kind). Worse or coined: `aim2_err_deg` and `aim2_w` keep the setting's run-era name AIM2; `aim5_lead_s` the same for
AIM5; `_projectiles_beyond_two` says where the slots sit, not what they hold (the projectiles past the two nearest);
`enemy_vel_led` is a coined short form for "the enemy's velocity with the lead applied".

### Not as asked

- The recordings are a fixed 40,000 frames (1,000 s), not each match played to its game's own end. Whole games ended inside them,
  by the game's counter: 7 to 12 a map, 91 in all, against 12 to 18 whole games and late rounds begun a map (145). The games under
  way at frame 40,000 are cut.
- The intermediate trees (gA, gB, gCDE) were proven on the 20 old recordings, by attribute, but not replayed on the ten whole-game
  recordings. The final game was replayed on all ten, and the tree-by-tree replays would only have located a fault that the
  final's replay did not show.
- One commit (`31277ee`), not four: the attribute rename touched files of every group, so the intermediate states are not the
  worktree's files. Each was proven as its tree (above).
- On the whole-game recordings the state is compared with the recording's. The 101 attributes the carry removed and the six
  narrowed ones (`_ld_ang`, `_ud_ang`, `evd_hist`, `long_dirs`, `stats`, `up_dirs`) are not compared there. They are compared,
  together with the carry's own attributes, only against the game before on the 20 old recordings. `stats`' shots, pickups, games
  and overtime counters are compared through the events, which are equal.
- The notes that end StepRecord's and SetUp's fields with the old local's name in brackets are still there.

### Found in the old game (nothing changed)

- `_hear_ok`'s cache key holds `id(self.state)`, so the PVS leaf memo (`pvs._memo`) fills depending on memory reuse. It is a pure
  cache, but its hash is not reproducible from run to run (Part 1, Hektik).
- `_in_ways` returns zeros: the old code returned before computing its inputs, and the teacher trained with zeros there (its
  docstring now says so).

### Lines no recording runs (the final game; `data/carry/proof/w038/never_visited.txt`)

```
fastnp.py norm: 14, 16
game_base1.py <module>: 39-40
game_base1.py fin_rate_parse: 117, 120-121, 123
game_base1.py surprise_frames: 288
game_base1.py _aim2_values: 328, 330, 332, 334, 336, 339, 342, 344
game_base1.py _aim6_values: 360, 362, 364
game_base1.py style_mix: 750-760
game_base2.py <module>: 136
game_base2.py walk_no_jump: 243
game_base2.py _win_live: 495, 497, 499, 501, 503, 505, 507
game_base3.py <module>: 294
game_base3.py _load_nav_json: 669-670
game_base3.py RouteField.add_goals: 854-855, 861-864
game_base3.py RouteField._grid: 955-990
game_base3.py RouteField.locate: 996-997
game_base3.py RouteField.ways: 1042-1070
game_drills.py GameDrillsPart._run_teach: 16, 44-110
game_drills.py GameDrillsPart._contest_start: 114-136
game_drills.py GameDrillsPart._item_run_start: 143, 147-181
game_drills.py GameDrillsPart._run_pick: 185-196
game_hand.py GameHandPart.pad_turn: 38
game_hand.py GameHandPart._sa: 82
game_hand.py GameHandPart.aim2_clear: 120-125
game_hand.py GameHandPart._aim2_err: 137
game_hand.py GameHandPart._step_keys_mouse_and_weapon: 353
game_inputs.py GameInputsPart._item_blocks: 54
game_inputs.py GameInputsPart.observe: 138-139
game_inputs.py GameInputsPart._sight_error: 242-259, 274
game_inputs.py GameInputsPart._in_yellow_armor_timers: 365, 371
game_inputs_belief.py GameInputsBeliefPart._rocket_aim_in_view: 120-138
game_jumps.py GameJumpsPart._jump_place: 11-106
game_jumps.py GameJumpsPart._jump_draw: 114-137
game_jumps.py GameJumpsPart._jump_solid_fix: 185-186, 200-202
game_jumps.py GameJumpsPart._jump_runup: 283-284
game_jumps.py GameJumpsPart._jump_runup_drop: 296, 298, 301, 303, 310
game_jumps.py GameJumpsPart._jump_line_spots: 337
game_jumps.py GameJumpsPart._jump_learn: 344-347
game_jumps.py GameJumpsPart._jump_far_spots: 375
game_jumps.py GameJumpsPart._rj_step: 388-408
game_jumps.py GameJumpsPart.rj_teach_label: 417-448
game_jumps.py GameJumpsPart._rj_place: 454-491
game_jumps.py GameJumpsPart._setup_runs_and_legs: 519-520
game_jumps.py GameJumpsPart._jump_ways_for_free_jumps: 684, 695, 701
game_jumps.py GameJumpsPart._stuck_start_tries: 719, 735
game_jumps.py GameJumpsPart._setup_rocket_jumps: 787, 822-830, 832, 839-860
game_jumps.py GameJumpsPart._step_run_pay: 874-911
game_jumps.py GameJumpsPart._jump_run_step: 925-1000
game_keys.py GameKeysPart.limit_keys: 31
game_keys.py GameKeysPart._fingers.act: 62-63
game_keys.py GameKeysPart._fingers: 90-91
game_keys.py GameKeysPart._step_take_actions: 178, 191
game_legs.py GameLegsPart._legs_vis_delayed: 32-35
game_legs.py GameLegsPart._move_labels: 46, 54, 61, 72-74, 92-145
game_legs.py GameLegsPart._legs_pre: 156
game_legs.py GameLegsPart._legs_step: 184, 208, 216-235
game_legs.py GameLegsPart.legs_prep: 260
game_legs.py GameLegsPart._setup_movement_network: 286, 315, 330
game_pay.py GamePayPart._high: 17, 22-26
game_pay.py GamePayPart._preaim: 34, 92
game_pay.py GamePayPart._cb_value: 162-174
game_pay.py GamePayPart._cb_burst: 187
game_pay.py GamePayPart._cb_frame: 260
game_pay.py GamePayPart._cb_pay_by_second: 369, 377-401
game_pay.py GamePayPart._cb_pick: 413, 424-432, 434-439, 476-488
game_pay.py GamePayPart._rc_line: 497-518
game_pay.py GamePayPart._rc_pick: 527-537
game_pay.py GamePayPart._rw_frame: 578
game_pay.py GamePayPart._pt_begin: 624
game_pay.py GamePayPart._ps: 635
game_pay.py GamePayPart._pt: 644
game_pay.py GamePayPart._pt_end: 653
game_pay.py GamePayPart._wb_on: 666, 668
game_pay.py GamePayPart.item_race: 687
game_pay.py GamePayPart._wb_chance: 728-729
game_pay.py GamePayPart._wb_blend: 768-769
game_pay.py GamePayPart._wb_result: 797
game_pay.py GamePayPart._step_costs_sounds_and_counters: 895, 931-947
game_pay.py GamePayPart._step_damage_pay: 998-1002, 1011, 1025-1026, 1029
game_pay.py GamePayPart._step_item_decay_and_seek: 1082-1099
game_rounds.py GameRoundsPart._pro_hop: 10-13
game_rounds.py GameRoundsPart._game_init: 44-45, 47, 51, 53, 85-86, 88, 92
game_rounds.py GameRoundsPart._game_draw: 128, 131-138
game_rounds.py GameRoundsPart._game_start: 165
game_rounds.py GameRoundsPart._game_step: 245-258
game_rounds.py GameRoundsPart._moments_load: 370, 373, 387-388
game_rounds.py GameRoundsPart._pro_start: 485
game_rounds.py GameRoundsPart._moment_draw: 523, 526
game_rounds.py GameRoundsPart._moment_names: 534-541
game_rounds.py GameRoundsPart._moment_take: 545-551
game_rounds.py GameRoundsPart._moment_set: 556-580
game_rounds.py GameRoundsPart._step_respawns_and_deaths: 654-655, 657, 659-663, 670-671, 673-674, 677-679, 684-705
game_rounds.py GameRoundsPart._step_round_ends: 739-741, 745-746, 754
game_rounds.py GameRoundsPart._round_begin: 771-843
game_scripted.py GameScriptedPart._new_goal: 10-22
game_scripted.py GameScriptedPart._enter: 29-38
game_scripted.py GameScriptedPart._script_actions: 47-148
game_scripted.py GameScriptedPart._runner_keys: 158-177
game_scripted.py GameScriptedPart._walk_keys: 181-214
game_scripted.py GameScriptedPart._lob: 221-282
game_scripted.py GameScriptedPart._trick_goals: 327-364
game_senses.py GameSensesPart.brain_in: 46
game_senses.py GameSensesPart._bel_src: 78-80
game_senses.py GameSensesPart._bel_base: 87
game_senses.py GameSensesPart._blind_src: 112
game_senses.py GameSensesPart._hf_place: 229-230
game_senses.py GameSensesPart._hear_ok: 269
game_senses.py GameSensesPart._wait_on: 291
game_senses.py GameSensesPart._death_seen: 300
game_senses.py GameSensesPart._sm_update: 321
game_senses.py GameSensesPart._in_small_items: 365, 380
game_senses.py GameSensesPart._belief_update: 434
game_senses.py GameSensesPart.note_hit: 501-502
game_senses.py GameSensesPart._hear: 571
game_senses.py GameSensesPart._los: 592-594, 600
game_senses.py GameSensesPart._in_dodge: 642, 658, 662
game_senses.py GameSensesPart._sm_note: 742
game_senses.py GameSensesPart._proj: 769
game_senses.py GameSensesPart.proj_clear: 834-839
game_senses.py GameSensesPart._v02_others: 921
game_senses.py GameSensesPart._es_update: 1000
game_senses.py GameSensesPart._v02_clear: 1106-1107
game_setup.py GameSetupPart.level: 43
game_setup.py GameSetupPart._acq_need: 79-80
game_setup.py GameSetupPart._fresh: 129-130
game_setup.py GameSetupPart._fresh_weapons: 155, 157-165, 184, 186-190, 192-194
game_setup.py GameSetupPart._spawn: 199-208
game_setup.py GameSetupPart._spawn_at: 236-239
game_setup.py GameSetupPart._clock_seats: 251-255
game_setup.py GameSetupPart._setup_items: 501
game_step.py GameStepPart._items_pickups: 210, 212, 236-238, 281-284, 286, 307-310, 341-342
game_targets.py GameTargetsPart._teach_update: 56, 59, 63-84
game_targets.py GameTargetsPart._teacher_hand: 92
game_targets.py GameTargetsPart._move_teach: 105-107, 109, 119-143, 155-156
game_targets.py GameTargetsPart._move_ways: 166-180
game_targets.py GameTargetsPart._teach_drop: 185-203
game_targets.py GameTargetsPart._trip_goal: 227
game_targets.py GameTargetsPart._alt: 240-244, 247-250, 254, 258-259
game_targets.py GameTargetsPart._in_routes: 276
game_targets.py GameTargetsPart._rule_contested: 305
game_targets.py GameTargetsPart.intent_rule: 326, 405-415
game_targets.py GameTargetsPart._cmb_ahead: 430
game_targets.py GameTargetsPart._cmb_points: 444-460
game_targets.py GameTargetsPart._cmb_arrive: 471-498
game_targets.py GameTargetsPart._fg_apply: 521-526
game_targets.py GameTargetsPart._fg_note: 540-544
game_targets.py GameTargetsPart.fg_state: 549-551
game_targets.py GameTargetsPart.fight_feat: 568
game_targets.py GameTargetsPart._fight_feat: 620
game_targets.py GameTargetsPart._order_feat: 670
game_targets.py GameTargetsPart.keep_feat: 892-896
game_targets.py GameTargetsPart.intend: 922-924, 926, 998-1000
game_targets.py GameTargetsPart.head_events: 1023
game_targets.py GameTargetsPart._hold_at: 1029
game_targets.py GameTargetsPart._open_init: 1087
game_targets.py GameTargetsPart._open_step: 1145
game_targets.py GameTargetsPart._setup_holding_places: 1430
game_truth.py GameTruthPart._aware_log: 37, 78
game_truth.py GameTruthPart._trk_on: 142
game_truth.py GameTruthPart._trk_step: 154
game_truth.py GameTruthPart._race_cols: 189, 195
game_truth.py GameTruthPart._trk_cols: 224, 229
game_truth.py GameTruthPart.aux: 259, 273
game_truth.py GameTruthPart._ctl_step: 434
game_weapons.py GameWeaponsPart._drop_weapon: 15
game_weapons.py GameWeaponsPart._drops_step: 72-81
game_weapons.py GameWeaponsPart._explode: 460, 462
game_weapons.py GameWeaponsPart._explode_ql: 530
game_weapons.py GameWeaponsPart._step_trigger: 666, 671
game_weapons.py GameWeaponsPart._shot_projectile: 761, 796, 822, 833
game_weapons.py GameWeaponsPart._shot_pellets: 844, 864
game_weapons.py GameWeaponsPart._shot_instant: 891, 909
inputs_groups.py GameInputGroupsPart._in_enemy: 74-106
inputs_groups.py GameInputGroupsPart._in_lead: 209-221
inputs_groups.py GameInputGroupsPart._in_projectiles: 307
inputs_groups.py GameInputGroupsPart._in_clock_and_score: 432-443
inputs_groups.py GameInputGroupsPart._in_game_left_and_his_noise: 560, 570-575
inputs_groups.py GameInputGroupsPart._in_his_place_on_the_map: 588
inputs_groups.py GameInputGroupsPart._v02_update: 663-664
inputs_teacher_only.py GameInputsTeacherOnlyPart._in_holding_places: 51
jump_links.py load: 35
jump_links.py inputs: 98
movement_env.py arrive_points: 126-150
movement_env.py MoveEnv.__init__: 276-390
movement_env.py MoveEnv._reset: 393-435
movement_env.py MoveEnv.place: 439-449
movement_env.py MoveEnv.observe: 465, 484-494, 511, 540-549, 553
movement_env.py MoveEnv._floor_rays: 563-566
movement_env.py MoveEnv._c2_clear: 576-577
movement_env.py MoveEnv._way: 587-595
movement_env.py MoveEnv._look_draw: 602-615
movement_env.py MoveEnv._c2_pay: 621-651
movement_env.py MoveEnv._c2_ep: 658-665
movement_env.py MoveEnv.limit_keys: 669-678, 686-698
movement_env.py MoveEnv.limit_keys.act: 680-685
movement_env.py MoveEnv.mouse_turn: 703-711
movement_env.py MoveEnv.step: 714-825
paths.py <module>: 8
pvs.py Vis.__init__: 46
pvs.py Vis.sees: 87
qsim.py _init_locate: 108-109
qsim.py locate_grid: 119, 121, 125-128
qsim.py World.__init__: 165
qsim.py World.trigger_spots: 200
qsim.py World.set_params3: 221-222
qsim.py World.set_params4: 229-230
qsim.py World.set_snap: 237-238
qsim.py World.add_solids: 250
qsim.py World.items: 260
qsim.py World.set: 266-267
qsim.py World.rays_md: 308-309
rocket_jumps.py load: 47, 50
rocket_jumps.py stack: 67-72
rocket_jumps.py linked_all: 145-147
win_judge.py init: 46-57
win_judge.py save: 115-116
win_judge.py race_p: 157
win_judge.py items_load: 170
win_judge.py items_term: 196
```
