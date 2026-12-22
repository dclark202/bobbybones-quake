---
name: playtest-server
description: Put up, check, bring back or stop a local, unlisted Quake Live play-test server on this PC with a saved network, for the owner to play against. Use only when the owner asks for a local play-test server to be put up, checked or taken down. Not for the public server (that is the owner's private public-server skill) and not for a weights release (release-weights).
---

# The local play-test server

Steps around `server/start.sh`, `server/checks.sh` and `server/stop.sh`. The owner names what plays; the design session decides
nothing here. What a newcomer reads about the same server: `docs/guide/SERVE.md`.

## It never

- touches the public server or `private/`;
- removes a container or an image, or sets `RM=1`: stopped containers are kept;
- stops a container `server/start.sh` did not start;
- builds, starts a container or plays the checks' game while a training run goes (`STATE.md`, "Running") without the owner's word
  for exactly that: the build and the check game take cores from the run;
- changes a setting, a save or the code to make a check pass.

## The owner's standing rules

- The default map is **aerowalk** (12-14). `start.sh`'s own default is bloodrun, so always give the map.
- His request to put a server up is the go for the build, the start and the checks together: do not ask again when they pass
  (12-14). Ask only when a check fails, the server would play something else than he named, or a training run is going.
- 3.0c and later saves play here; nothing is built for older ones (12-07).
- The server runs on the four cores kept free for him, 16 to 19 (12-21); `start.sh` sets it. Prove it when a run is going: `docker inspect <name>
  --format '{{.HostConfig.CpusetCpus}}'` prints `16-19`.
- He plays with the save's own settings, whole: no aim or game setting is ever given on the command line.

## Start

Work in the main checkout, `~/gh/qlbot2`. Needed from him: the save. None named: the one in `STATE.md`'s "Server" row; say which.

1. **A run going?** Read `STATE.md`, "Running". If so, say it and ask before step 4.
2. **The code committed?** `git status --porcelain -- game settings teacher checks runtime server` prints nothing. The image is made
   from `HEAD` and named after it; `start.sh` refuses otherwise. Uncommitted work of another session there: stop and say so.
3. **What is there already?** `docker ps -a --format '{{.Names}}  {{.Image}}  {{.Status}}  {{.Ports}}'`
   - The same save on a kept container, and he wants that one again: go to "Bring one back".
   - Otherwise choose a free name, `qlduel_<version>` (e.g. `qlduel_ex303`). `start.sh`'s default `qlduel` is taken by a kept one.
   - Port 27970 in use by a running container: another `PORT` (27971); never stop the other one for it.
4. **Start:**

   ```bash
   SAVE=$HOME/gh/qlbot2/data/runs/<run>/policy.pt NAME=qlduel_<version> bash server/start.sh aerowalk
   ```

   The save's path is absolute; an exploiter's is `data/exploiters/<ex_N.N_n>/<save>.pt`. The folder's name becomes the version's
   name and the data folder (`data/duellive_<folder>`). It builds `qlbot:<commit>` when absent (minutes) and waits for the brain.
   **Success:** a line with `brain ready` and a line `map file check ...: same`.
5. **Check:** `bash server/checks.sh qlduel_<version>` (about 10 minutes; it plays a game on port 27972 and keeps that container
   stopped). **Success:** `RESULT: 4 passed, 0 failed`: the settings on his container, then settings, inputs (equal to the bit)
   and a whole game with no error line on the check game.
6. **Tell him:** `connect 127.0.0.1:27970`, no password, not listed; which save and map; the checks' result. In the game: `!help`,
   `!map <name>`, F3 starts a real ten-minute game.
7. **Record** (below).

**Bring one back:** `docker start <name>`, then read the end of `<its data folder>/duelbot.log` for a new `brain ready`. It plays the
image and save it was made with, not today's code: say so. No new checks are needed for an unchanged container.

**The public server's own code here** (its `!version`, its fixes): the same command run in the worktree `STATE.md` names as the live
image's ("On the public servers"). An image made from main does not have what that branch has until it is merged; `git log
main..server-version --oneline` shows what is missing. Say this to him when he compares the two.

## When something fails

| What you see | What to do |
|---|---|
| `REFUSED: ...` | Nothing was started. It names the cause (name, port, uncommitted code, no save): fix your command; never force |
| `BUILD FAILED` | Report the last lines of the build. Do not edit the Dockerfile on your own |
| `NOT READY` or `brain failed` | `docker logs <name>` and the newest `<data>/brain_*.log`; report the first error; `bash server/stop.sh <name>` |
| `map file check` is not `same` | His game maps differ from the ones he trained on: report it; he does not play on it as if it were right |
| `FAIL (a)`, `(b)` or `(c)` | Tell the owner at once with that check's output, and that the server is up but not proven. `checks.sh`'s head says what each compares. One more run of the check is allowed when another job was loading the machine; say both results |
| He says it lags | First his own frame time: over 25 ms at p99 is the player too slow for the cores, not the run (ex_3.0_3 on 16 to 19, `docs/runs/ex_3.0_3/server/SERVER.md`). `<data>/timing.txt` (a line a minute: frame median, p99, max, the share over 25 ms); and what else the machine was doing |

## Branches

A play test runs from `main`'s image. Server work tried on a branch goes back into `main` as soon as it is proven, and the branch and its worktree
are closed (skill `sync`, Branches and worktrees).

## Stop

`bash server/stop.sh <name>` on his word. **Success:** `stopped <name> (kept: docker start <name> brings it back)`. It refuses a
public server's container and one this repository did not start.

## Record

- `docs/runs/<run>/server/SERVER.md` (an exploiter's too: `docs/runs/ex_3.0_2/server/SERVER.md` is the pattern): container, image,
  commit, save, map, port, data folder, the checks' result lines; at the stop, when, and what he said about playing him, in his words.
- `WORKLOG.csv`: one short row when it goes up (kind `build`, added with `tools/sync/worklog.py` (skill `sync`)), its result filled
  in at the end with its `set`.
- `STATE.md`, the "Server" row: what is up, or what was stopped and kept. The old text is replaced, not added to.
- One commit of these with explicit `git add`; no push.

## Keeping this skill true

When one of the files below changes, or the owner corrects anything this skill covers, edit this file in the same turn: replace the
old text, add nothing beside it. No address, id, password or personal path is ever written here: the repository is public.

Describes: server/start.sh, server/checks.sh, server/stop.sh, server/container_marks.sh, server/Dockerfile, server/plugin/duelbot.py, docs/guide/SERVE.md
Checked: 2026-12-21 19:49
