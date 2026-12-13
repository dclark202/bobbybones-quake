# Training your own BobbyBones

Continue 3.0d's training in the simulator, with 3.0d's own settings or with your changes to the game, the pay or the trainer.
The trainer starts from a save (a network with its optimizer and its league of past snapshots); the 3.0d release carries one.

## What you need

- Windows or Linux (what differs on Linux: [below](#on-linux)), Python **3.12.7** exactly ([python.org](https://www.python.org/downloads/release/python-3127/)): the game refuses to load
  under any other interpreter, numpy or scipy, because its numbers depend on them (`settings/interpreter.toml`)
- Microsoft C++ Build Tools 2022 (or Visual Studio 2022) with "Desktop development with C++", for the physics engine's library
- Quake Live from Steam, for its maps
- An NVIDIA card with CUDA for the network's updates, many CPU cores for the simulator's processes, and a lot of memory: 3.0d's
  trainer with a check beside it peaked at 93.8 GB committed memory (Windows' page file counts)

## Set up (once)

1. Clone, make a virtual environment with Python 3.12.7, install the requirements:

   ```powershell
   git clone https://github.com/dclark202/bobbybones-quake
   cd bobbybones-quake
   py -3.12 -m venv .venv
   .venv\Scripts\pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
   ```

2. Unpack the two downloads of the [3.0d release](https://github.com/dclark202/bobbybones-quake/releases) at the repository's
   root, build the engine, copy the maps from your Quake Live install (the last step checks every game data file):

   ```powershell
   Expand-Archive $HOME\Downloads\bobbybones-game-data.zip -DestinationPath .   # data\game\
   Expand-Archive $HOME\Downloads\bobbybones-3.0d.zip -DestinationPath .        # data\runs\duel_gru_3_0d\
   game\engine\build.bat                                                       # data\game\qsim.dll
   .venv\Scripts\python tools\setup\maps.py
   ```

3. Check the game plays: `.venv\Scripts\python -m tests.server.test_seat` (a game on Blood Run through the server's code path;
   it ends with `0 failure(s)`).

## A run

1. Make the run's file: copy [continue_3_0d.toml](continue_3_0d.toml) to `docs\runs\<your run>\run.toml` and set its `name`, its
   `until` (the stop time) and, on a PC other than the owner's, `workers` and `trainer_cpu_mask` (the comments say how).
2. Point the start at your Python and try a dry run (every check, nothing started):

   ```powershell
   $env:QLBOT2_PY = "$PWD\.venv\Scripts\python.exe"
   powershell -ExecutionPolicy Bypass -File tools\train30_start.ps1 -Run <your run> -DryRun
   ```

3. Start it (the trainer runs hidden; it copies the start into `data\runs\<name>\` and trains from there):

   ```powershell
   powershell -ExecutionPolicy Bypass -File tools\train30_start.ps1 -Run <your run>
   ```

   Its log: `data\runs\<name>\trainer.log`, one line block an update. Every 20 updates (`check_every`) and at the end it plays 200
   games against the control and writes them to `data\runs\<name>\checks\`.
4. Stop it with `powershell -ExecutionPolicy Bypass -File tools\train30_stop.ps1 -Run <your run>`; continue a stopped run with
   `-Resume` on the start.
5. Play your network: `SAVE="$PWD/data/runs/<name>/policy.pt" bash server/start.sh` ([SERVE.md](SERVE.md)).

## On Linux

Run on CachyOS since 2026-12-13. The same steps, with these commands in place of the PowerShell ones:

   ```bash
   uv venv --python 3.12.7 .venv                      # Python, then the requirements
   uv pip install --python .venv/bin/python -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match
   bash game/engine/build.sh                          # gcc: data/game/libqsim.so
   .venv/bin/python tools/setup/maps.py
   .venv/bin/python -m tests.server.test_seat
   bash tools/train30_start.sh -Run <your run> -DryRun
   bash tools/train30_start.sh -Run <your run>
   bash tools/train30_stop.sh -Run <your run>
   ```

- The scripts take .venv's Python (`settings/interpreter.toml` [where] linux) unless `QLBOT2_PY` names another.
- `trainer_cpu_mask`: Linux and Windows number the same cores differently. `lscpu --extended` shows the fast ones (the highest MAXMHZ).
- Memory: a swap file takes the place of Windows' page file. The simulator's processes hand their data over in `/dev/shm`.
- The game plays very slightly differently from Windows (another compiler and maths library), so a save is compared on one system.

## Changing things

- **The game** (weapons, items, senses, the hand's limits, the pay): `settings/game.toml`, one file read by training, the checks
  and the server alike. Change it there, never on a command line.
- **The trainer's values** (rates, sizes, the league, the machine): `settings/train30.toml`, or a run's own `[settings]` and
  `[[schedule]]` in its run file (a schedule moves a value in a straight line between two updates).
- **The code**: `game/` (the simulator's game layer; the engine's C source in `game/engine/`), `teacher/` (the network and the
  trainer, entry `teacher/train/trainer30.py`), `checks/`, `server/`. `SPEC.md` lists every input, output, goal and pay, written
  from the code by `tools/spec_writer.py`; `docs/design/` has a page for each part.
- **Tests**: `tests/` (each file runs with `python -m tests.<folder>.<file>`, or the folder with `pytest`); the names' tests
  (`tests/names/`) check that every input, goal and pay does what its name says.
