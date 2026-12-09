# 3.0d's local play-test server (WORKLOG W-081)

Built 2026-12-09 by an Opus worker on the owner's word ("Put 3.0d on a local server for me"). Local and unlisted only: no public
deploy, no weights release, no push.

## Joining

| | |
|---|---|
| Connect | `connect 127.0.0.1:27970` in the Quake Live console (no password, not in the server list) |
| Map | Blood Run at the start; `!map <name>` changes to any of the ten duel maps (bloodrun, aerowalk, lostworld, sinister, furiousheights, battleforged, campgrounds, hektik, toxicity, cure); `!maps` lists them |
| Bobby | Joins when a person is on the server and stands still while nobody is; warmup spawns him and you with the weapons he trained with; **F3** starts a real ten-minute game (the game's own spawn, the scoreboard and the map vote at its end) |
| His aim | `!aim default`: 3.0d as it trained, every value of its own saved per-player block (the server starts on it). `!aim max`: the same with the eyes' limits taken off (reaction and notice 25 ms, no sight error, no flinch, the enemy's speed and projectiles read 25 ms late); the hand as trained. A switch starts his game again (a few seconds; his memory starts over) |
| `!note <text>` | Writes what you noticed into the session's log, with the state of the game |
| Mind view, games site | `http://localhost:8765/`, `http://localhost:8766/history/` (`!mind off` / `!mind on`, the owner) |
| Stop | `docker stop qlduel_v30d` (kept, not removed; `docker start qlduel_v30d` brings it back). The mind view and the games site end by themselves ten minutes after the container stops (`server/helpers_30d.py`); after a `docker start`, `HELPERS_ONLY=1 bash server/start_30d.sh` starts them again |

Container `qlduel_v30d`, image `qlbot:30d-6ff8ee7` (4.73 GB: 3.0c's image `qlbot:30c-7971acf`, this repository's pinned interpreter
and torch, its code at commit 6ff8ee7; commit 1c1a704 after it changes only `server/helpers_30d.py`, which runs on the PC), data folder `data/duellive_v30d` (the brain's and the plugin's logs, the sessions, the mind
view's log, the games site's input), the save mounted read-only from `data/runs/duel_gru_3_0d/policy.pt`, the game's data folder
`data/game` mounted read-only.

## What was built (`server/`)

| File | What it does |
|---|---|
| `plugin/duelbot.py` | The minqlx plugin (the image's Python, 3.12.3): it reads the real game every frame (both players' place, speed, view, health, armor, weapons, ammo, crouch, the keys that ran, scores and damage counts, the projectiles, the items, the game's clock), sends it to the brain and plays the command it answers (`set_bot_input`). The plumbing is 3.0c's server's (Bobby added and kept in the game, F3, the map list, the session logs the games site reads, the warmup loadout, his `cg_autoHop` as he trained: off). Named `duelbot` because the image's other plugins (`ladder`, `banter`, `botmode`) look for that name |
| `brain.py` | The brain process, under the pinned interpreter in the image (`/opt/py`: Python 3.12.7, numpy 2.0.2, scipy 1.13.1, torch 2.7.1 CPU). One per map and aim level. Writes `served_<map>_<aim>.json` (what it plays under), the mind view's log, and with `BOBBY_RECORD=1` every frame for check (b) |
| `seat.py` | `ServerGame`: 3.0d's save in seat 0 of this repository's game (`game/` `DuelEnv`), played by the checks' one player (`checks/torch_seats.py`: `teacher/torch_policy.py`'s network, `teacher/train/draw30.py`'s draw), under the save's whole per-player block (`settings.use(..., player=block)` and `set_seat_block`); seat 1 filled from the real game. Its frame runs step()'s phases in step()'s order, the real game in place of the phases that move the world (below) |
| `Dockerfile.30d` (+ `.dockerignore`) | The image |
| `start_30d.sh` | Builds the image if it is not there, starts the container and the two helpers; refuses on code not committed, an existing container or a held port |
| `helpers_30d.py` | The mind view and the games site (the first repository's `tools/mind_view.py` and `tools/local_games.py`, building into `data/local_site_v30d` here), hidden, ended when the container has been down ten minutes |
| `check_settings_30d.py`, `check_inputs_30d.py`, `check_game_30d.py`, `rcon_30d.py` | The checks (below); a console command to the server from inside its container |
| `tests/server/test_seat_30d.py` | The server's names do what they say (aim levels, the game clock, a forced action reaching the command, a pickup, a death and a respawn): 16 checks, 0 failures |

Also changed: `settings/__init__.py` and `game/qsim.py`: the engine's library is named by the settings loader on every platform
(`data/game/qsim.dll` on Windows, `libqsim.so` elsewhere, or `QLBOT2_QSIM`); on Linux `game/qsim.py` looked for it in the data
folder's `repo/sim/`. Nothing else in `game/`, `teacher/` or `checks/` changed.

### One frame on the server (`server/seat.py` `ServerGame.frame`)

1. A seat the game brought back: the game's own `_fresh` (as `_spawn`); every seat filled from the real game.
2. step()'s costs-and-sounds phase: the sound clocks, jumps and teleports heard, the speed history; the jump held.
3. step()'s trigger phase on the real game's shots: reloads, the lightning gun's deafness, `_hear`, `_hf_steps`, `hear`, `note_noise`, `note_shots`.
4. step()'s damage phase on the game's damage counts: the dodge's marks, pain sounds (the game's own reach and visibility rule), damage per member, `note_dealt`, the flinch, the hit feedback, the keep choice's clocks.
5. The items (`note_respawn`, the pickup's sound, `note_take`, `note_pickup`, his target reached), the dropped weapons, the projectiles in flight (a projectile keeps its slot while it flies).
6. step()'s way phase itself (`_step_way_pay`: a target given up, the hunt, the holding places).
7. Deaths (`note_death`, the respawn wait `_wait_on`) and the game's clock and score (a real game's own; in warmup a ten-minute clock); a new game: memory and beliefs anew, as a round's start.
8. step()'s sight-and-hearing phase itself, then `observe()`.
9. The checks' one player: the network and the frame's draw (`TorchSeats.frame`; the person's seat is drawn by nobody: `NullSide`, its row thrown away).
10. step()'s action phases themselves (`_step_take_actions`, `_step_target`, `_step_keys_mouse_and_weapon`) and the trigger phase's switch of an empty gun; their result is the command.

## The checks

| Check | Script | Result |
|---|---|---|
| (a) What the running brain plays under, against the save's own block | `check_settings_30d.py` | On the owner's server (`qlduel_v30d`, aim default): 57 per-player names as the settings loaded them, 39 seat-0 values (`seat()`, `seat_aim`), 14 delays, network settings and target rules: **0 differences**. The dice's memory **127 ms** (keep share 0.821313 = exp(-25/127)), reaction 4 / notice 7 / the enemy's speed 4 frames (100 / 175 / 100 ms), the holding places out, the item hold, free contact and weapon-own the settings file's as the trainer played them (not the checks' fallback of `BACKLOG.md` B-11). Interpreter 3.12.7 / numpy 2.0.2 / scipy 1.13.1 / torch 2.7.1 CPU; the image's 170 code files equal commit 6ff8ee7's. The same on the check server (image f2973ac, 168 files) |
| (b) His inputs on the server against the game's own from the same frames | `check_inputs_30d.py` | A recording of the check game (12,000 frames, 5 minutes) replayed through `server/seat.py` with the recorded actions. **In the server's image: 10,884,000 of 10,884,000 inputs equal to the bit, his output scores identical**: the server's inputs are a deterministic function of the real game's frames through this repository's code. On the PC (Windows, the same pinned versions; torch's CUDA build on the CPU): 98.97% equal to the bit; the largest difference 0.00195 (the fight network's score fed back as an input: one step of half precision), all others under 1.4e-05 (the first at frame 2, in a sine: the two platforms' math libraries); his output scores within 0.0079 |
| (c) A real game: Bobby against the game's Nightmare bot (Sarge, skill 5), Blood Run | `check_game_30d.py`; `rcon_30d.py` set the time limit to 5 minutes | **14-2 to Bobby** (the game's own table: 14 kills, 2 deaths; damage dealt 2,556, taken 1,377; lightning gun 1,112 shots, 435 hits, 39%, all 14 kills). The real game's clock ran (the match started by itself: two bots are ready), the time limit ended it; the limit was set after the match had begun, so his clock read a ten-minute game (his "time left" 5 minutes too high in this check; a game started with F3 sets its ten minutes first). A minute on average: the enemy in his view 17.1% of frames, firing 17.4%; lightning gun in hand 94%. **0 error lines** in the plugin's, the brain's and the container's logs. The brain's time a frame: median 9.8 to 11.5 ms, 99th percentile 13.5 to 15.6 ms (one frame of 183 ms at the start) |

The names test: `python -m tests.server.test_seat_30d`: 16 checks, 0 failures (the aim levels, the game clock, the served block,
the dice's memory, the person's seat drawn by nobody, a forced row's keys, fire and turn reaching the command, a pickup, a death and
the respawn wait). The map file the real game plays (`pak00.pk3`) and the one his game is built from (`data/game`) are the same
(sha256, logged at every brain start).

## Differences from training

`DEVIATIONS.md` row 7: where the server reads from the real game what the simulator knows exactly (shots, damage, the ground, a
pickup's taker, a dropped weapon's knowledge, the weapon in his hand during a switch, the respawn wait). None of DEVIATIONS row 1's
older plugin differences carries over.

Not differences from training, but from 3.0c's server: an `!aim` switch starts a new brain (his memory starts over; 3.0c's switched
live); `!aim max` leaves `SM_FACE_DEG` (the enemy's facing error) at 15 degrees: it is a game setting, not a per-player one; the
mind view shows the brain's answer, its readout ahead (the enemy's place in 1, 2 and 4 s, what the enemy goes for, when he comes into
view, the races), "in control" and his own target, not the win table's chance nor his win value. Not built from 3.0c's server: `!weapons`,
`!version`, a person's aim remembered across visits, the input log every eighth frame (the brain's `--record` replaces it for checks).
