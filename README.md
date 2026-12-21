# BobbyBones

BobbyBones is a Quake Live duel bot trained from scratch by reinforcement learning. A neural network plays millions of games
against copies of itself in a fast simulator built on Quake 3's own movement and collision code, then plays people on a real
Quake Live server through a server plugin. Everything he knows he learnt by playing himself; recordings of people's games are
used only to measure human limits.

This is the second generation of the code (the 3.0 line onward). The first generation, with its open-weight releases 0.3.6 to
2.2e, is kept unchanged on the [`legacy`](https://github.com/dclark202/bobbybones-quake/tree/legacy) branch; each of those
releases still names the tag it runs at.

## Play him

- **Online:** look for "BobbyBones" in Quake Live's server browser.
- **On your own PC:** [docs/guide/SERVE.md](docs/guide/SERVE.md): a local server with Docker, playing the released network or your own.

## Train your own

[docs/guide/TRAIN.md](docs/guide/TRAIN.md): continue 3.0d's training, or change the game, the pay or the trainer and train from
there. The game, the trainer, the checks and the server all read the same settings and the same code, so what you train is what
the server plays.

## How he is built

- **Simulator** (`game/`): ioquake3's player movement and collision compiled into one library (`game/engine/`, `qsim5.dll` /
  `libqsim.so`) with Quake Live's settings, loading the game's own maps; a numpy game layer adds the weapons, items, sounds, clock
  and score as measured on a real server, and runs thousands of players at once on one PC.
- **The game's settings** (`settings/game.toml`): one file is the game, read by training, the checks and the server alike.
- **Network and trainer** (`teacher/`): the 3.0-line network (907 inputs every 25 ms: what he sees, hears and remembers) and
  its PPO trainer (`teacher/train/trainer30.py`, settings in `settings/train30.toml`), training on the ten duel maps against a
  league of his own past snapshots. Every input, output and pay is listed in `SPEC.md`, written from the code.
- **Checks** (`checks/`): 200 games against a control network every 20 updates of a run.
- **Game server** (`server/`): a Docker image with the Quake Live dedicated server and a patched
  [minqlx](https://github.com/MinoMino/minqlx) (`server/minqlx/`) that lets a plugin set a bot's keys and view each frame;
  `server/plugin/duelbot.py` rebuilds the network's inputs from the live game through the same game code and runs it.
- **Design and research** (`docs/design/`, `docs/research/`); each run's card, report and checks (`docs/runs/`).

## Fair

He plays under a human's limits: a human client's movement physics (Quake 3's own movement code with Quake Live's settings); he
knows where the enemy is only from what he can see (field of view, clear line of sight) or from the sounds the game would send
him, with no health readout (only the pain sounds a person hears) and item timers only from what he saw or heard; a hand with
a human's reaction (100 ms) and noticing (175 ms) times, aim error and key rate. He never misses on purpose. `SPEC.md` lists
exactly what he is given.

## The project's own records

`STATE.md` (where everything stands), `WORKLOG.csv` (every run, build, measurement and decision; kept on the owner's machine since 2026-12-21, so the newer W-numbers on these pages have no public row), `BACKLOG.md`, `DEVIATIONS.md`
(where what is built differs from what was asked) and `CLAUDE.md` (the rules the work follows) are the working records of the
project, kept public.

## License

The code: GPL-3.0 ([LICENSE](LICENSE)), as the bundled minqlx and ioquake3 code require. The released networks and game data:
CC-BY-4.0 ([WEIGHTS_LICENSE.md](WEIGHTS_LICENSE.md)). Quake Live's maps are id Software's and are not included.
