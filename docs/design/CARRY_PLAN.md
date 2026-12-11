# The plan for bringing the code into this repository

Status: **go given 2026-12-06** ("Have a subagent do this now"); stages 0 to 4 are being built on branch `carry` (`WORKLOG.csv` W-032). 3.0c has first priority: light tests on the spare cores only; anything heavy waits. The four forks at the end are taken as proposed until the owner says otherwise.

## The aim

This repository starts from 3.0c: its game is the baseline and its end is the meld's teacher. Only what the meld needs comes
over. Big files are split, the switches become one readable settings file, and the teacher is a lean folder that leaves the
repository once the meld has worked. Then the first repository is frozen.

## What the first repository looks like today

Read from its file list, sizes and imports at 3.0c's commit (`47f2017`), not line by line.

| Part | What is there |
|---|---|
| The simulator | One module, `sim/duel_env.py`, 21,190 lines. One class holds the game; its `step` is 1,931 lines and its set-up 1,221 |
| The switches | 470 reads of the environment in that module. 3.0c's command sets 305 of them and passes 171 arguments to the trainer, in a 446-line file carrying every run's comments since October |
| What a save carries | A list of switch names grown run by run (`PLAY_VARS`); a default that was never set is not stored |
| The trainer | 14,950 lines, importing about 45 modules of its own |
| The checks | About 2,000 lines over four files |
| The plugin | 3,962 lines with its own copies of the hand and the inputs |

## Where it ends up

```
game/        the game: physics, weapons, items, senses, hand, keys, rounds, pay. No network code
settings/    game.toml (the one settings file) and the loader
player/      the new network: brain, head, hands, critic (built from their design pages)
train/       the trainer for the new network, the league, the rollout workers
checks/      the arena, the readouts, the watcher
server/      the plugin, calling game/ for the hand, keys and inputs
teacher/     3.0c's end as a frozen player. Deleted after the meld
tests/       the replay proof and one test per name (rule 8)
tools/       the SPEC.md writer, start and stop scripts, backup
```

No file in `game/` over about 1,500 lines; no function over about 200. These two numbers are hand-set; a file that reads
better whole is left whole and noted.

## The settings

One file, `settings/game.toml`, grouped by part (physics, weapons, items, senses, eyes, hand, keys, rounds, pay). Each value
has a one-line description and its unit beside it.

- The game is built from a settings object. Nothing in `game/` reads the environment.
- No defaults in code. A missing value is an error; an unknown name is an error. So the file is the complete answer to
  "what is the right config".
- A switch that is always on in 3.0c stops being a setting: the code just does it. A switch that is off is deleted with its
  code. What remains are real quantities (a delay in ms, a rate, a share).
- The per-player block (eyes, hand, keys) is stored whole in every save and played in every seat (rule 10).
- A value that changes during a run is declared in the run's own file as a schedule on the clock (name, start, end, from
  update, to update). That replaces the live file, the ramp script and the accept checks.
- `SPEC.md` is written by a tool from the code and this file, and a run's start refuses if they disagree.

**Fork for the owner.** Rule 6 says one file is the game. Pay and the round mix are training's, not the server's. I propose
they sit in the same file under their own headings, so one file still says everything a run plays and pays. The other way is
a second file per run; I think that reopens the door to settings in a run's command.

## The stages

Each stage ends with a proof. The proof for the game is a **fixed-seed replay**: the same seeds and the same actions fed to
the first repository's game and to this one, compared frame by frame on the full state and on every input, on all ten maps.

| # | Stage | Proof it is right |
|---|---|---|
| 0 | **Record the reference** from the first repository at 3.0c: replays with 3.0c's own network playing both seats, covering whole games, pro starts, every weapon, deaths, teleports, pickups | The record says what share of the simulator's lines it visited |
| 1 | **Copy the game as it is** (the simulator, the engine's source built here, the map data) and nothing else | Replay identical on every frame |
| 2 | **Settings.** Every environment read becomes a field of the settings object, at 3.0c's value | Replay identical |
| 3 | **Cut what is off.** Practice rounds at zero, pays at zero, old aim models, old belief code, old input groups not in 3.0c's list, every branch for an older run. Cut in groups, a replay after each | Replay identical after every group; the cut list is shown to the owner |
| 4 | **Split** the module into `game/`'s files and the long `step` into its phases | Replay identical |
| 5 | **The teacher.** Only the code that makes 3.0c's end play, its save, its 907 inputs built from the game's state | Its outputs here equal the first repository's on the reference frames; 200 games against itself in each repository give the same readouts |
| 6 | **The checks**: arena, readouts, watcher | The teacher against 2.2e's end here matches 3.0c's own last check |
| 7 | **Names and tests.** Run-era names renamed for what the part does; one test per input, output and pay; the `SPEC.md` writer | Tests pass; replay identical after the renames |
| 7b | **The trainer for 3.0c's network** (owner 12-07: 3.0d trains here). The first repository's trainer, rollout workers and league, trimmed to what a run from 3.0c's end uses, reading the one settings file; values that change during a run are a schedule in the run's file; start and stop scripts. Old shape: it lives in `teacher/` and leaves with it | Two updates from 3.0c's end, same seeds, equal here and in the first repository; then rule 20's three tests before a start |
| 8 | **The new network and its trainer**, from the design pages (each approved first) | The three tests before a start (rule 20) |
| 9 | **The server plugin**, calling `game/` | Inputs in a real game equal the simulator's on the same moments |
| 10 | **After the meld works:** `teacher/` and the data only it reads leave the repository (archived with its save to the backup drive); the first repository is frozen | The repository's tests pass with the folder gone |

Stages 1 to 4 are done on a branch (`carry`) and reach `main` as the split, cleaned game, so `main` never holds the
21,190-line file. Stages 1 to 7 need no graphics card and can begin while 3.0c runs, on the owner's word (rule 23), from
commit `47f2017`; stage 0 needs 3.0c's end.

## The teacher, kept lean

- It is copied, not tidied: trimmed only of what never runs when it plays. Tidying code about to be deleted risks changing it.
- Nothing imports from `teacher/` except the meld's trainer and the checks.
- Its inputs that this repository does not keep (those made from the pros' choices, the old movement network's) are built
  inside `teacher/` from the game's state. If one cannot be built from outside the game, that is a line in `DEVIATIONS.md`
  and a question to the owner.
- The pay 3.1 keeps (the judge, the item table) is not the teacher's; it lives in `game/` until the run that deletes the judge.

## What stays behind

About 30 older simulator versions and the generated twin; 16 old input lists; the old trainer apart from the rollout workers
and the league; most of the 266 files under `tools/`; old run folders and history; the public servers' setup; `private/`.

## Weaknesses, unasked

- **A replay only proves the lines it visits.** A branch cut or broken in code the reference never reaches passes silently.
  So stage 0 measures coverage, and any kept line the reference never visits is listed for a targeted replay or a cut.
- **The engine rebuilt here may not match to the bit** (a different compiler rounds differently). If so, the proof becomes
  "identical with the first repository's own engine binary", and the rebuilt one is compared by game statistics. That would
  be reported, not settled quietly.
- **"Always on" is judged from 3.0c's command.** A switch on in training but off on the server (or the reverse) must stay a
  setting. The checks' training-only list in the first repository names these; it is read before stage 2.
- **Stage 3 is the largest and the least mechanical.** The worker proposes each group of cuts; the design session reads the
  cut list against 3.0c's settings before it is made.
- **The teacher's inputs built from outside the game** may turn out to need state the cleaned game no longer keeps. Then the
  game keeps that state until stage 10, marked as the teacher's.

## For the owner to decide

1. The settings fork above: pay and round mix in the one file (proposed) or a file per run.
2. Whether stages 1 to 7 start while 3.0c runs (on at most 4 cores, no graphics card) or after it ends.
3. Whether the branch-then-`main` route is wanted, or everything on `main` from the first copy.
4. The size limits for a file and a function (1,500 and 200 lines proposed).
