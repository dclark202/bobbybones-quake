# A local game server with BobbyBones

A Quake Live dedicated server on your PC, unlisted and without a password, where BobbyBones plays whoever joins (or the game's own
bot while nobody is on). The server runs in Docker; the network runs inside it through the same game code it trained in.

## What you need

- Windows with [Docker Desktop](https://www.docker.com/products/docker-desktop/) running, and [Git for Windows](https://git-scm.com/)
  (its Git Bash runs `server/start.sh`); or Linux with Docker (any terminal; your user in the `docker` group)
- Quake Live from Steam (to play, and for its maps)
- Python 3.12.7 with this repository's requirements (only to copy the maps once; see [TRAIN.md](TRAIN.md), steps 1 and 2)
- About 10 GB of disk: the server image is about 3.7 GB

## Steps

1. Clone, and unpack two downloads from the [3.0d release](https://github.com/dclark202/bobbybones-quake/releases) at the
   repository's root:

   ```powershell
   git clone https://github.com/dclark202/bobbybones-quake
   cd bobbybones-quake
   Expand-Archive $HOME\Downloads\bobbybones-game-data.zip -DestinationPath .   # data\game\: walking maps and their tables
   Expand-Archive $HOME\Downloads\bobbybones-3.0d.zip -DestinationPath .        # data\runs\duel_gru_3_0d\: the network
   ```

2. Copy the ten duel maps out of your Quake Live install (they are id Software's, so not in the downloads); it also checks every
   game data file:

   ```powershell
   .venv\Scripts\python tools\setup\maps.py
   ```

3. Start the server from Git Bash (the first start builds the image: it downloads the Quake Live dedicated server with steamcmd and
   compiles minqlx and the engine, several minutes):

   ```bash
   bash server/start.sh bloodrun
   ```

   It prints `brain ready` and `map file check ...: same` when he is ready.

4. In Quake Live open the console and type `connect 127.0.0.1:27970`.

Stop it with `docker stop qlduel`; `docker start qlduel` brings the same container back, `docker rm qlduel` removes it.

## Options

Set them in front of the command, e.g. `DUEL_OPP=bot PORT=27971 NAME=qltest bash server/start.sh lostworld`.

| Option | What it does |
|---|---|
| the map (first argument) | aerowalk, battleforged, bloodrun, campgrounds, cure, furiousheights, hektik, lostworld, sinister or toxicity |
| `SAVE` | the network to play, an absolute path (default `data/runs/duel_gru_3_0d/policy.pt`); e.g. your own run's `data/runs/<run>/policy.pt` |
| `DUEL_OPP=bot` | the game's own bot plays him while nobody is on (`DUEL_BOT_SKILL`, default 5) |
| `NAME`, `PORT` | the container's name (default `qlduel`) and the game's port (default 27970) |
| `PASSWORD` | a password for the game |
| `QLX_OWNER` | your Steam id, so minqlx gives you its admin commands (or a line `QLX_OWNER=<id>` in `data/owner.env`) |
| `DATA` | the server's own folder for logs and game records (default `data/duellive_<run>`) |

## Good to know

- **Your changes:** the image is built from the committed code (`git archive` of `game settings teacher checks runtime server`)
  and named after the commit, so the start refuses while those folders hold changes not committed. Commit, then start: a new
  commit builds a new image.
- **What he reads of the game:** the plugin rebuilds his 907 inputs from the live game every frame through `server/seat.py` and
  the same game code as training. Where the real server and the simulator still differ is listed in `DEVIATIONS.md`.
- **Logs:** `<DATA>/duelbot.log` (the plugin), `<DATA>/brain_<map>.log` (the network's process: frame times, errors),
  `<DATA>/timing.txt`, and `docker logs qlduel`.
- **The server's console password** (`zmq_rcon_password` in `server/config/entrypoint.sh`) is a fixed word meant for a local
  server: change it before opening that port to anyone else.
