---
name: playtest-server
description: Start or stop a local, unlisted Quake Live play-test server on this PC with a saved network, for the owner to play against. Use only when the owner asks for a local play-test server to be put up, checked or taken down. Not for the public server (that is the owner's private public-server skill) and not for a weights release (release-weights).
---

# The local play-test server

A fixed checklist around `server/start.sh`, `server/checks.sh` and `server/stop.sh`. It decides nothing: the owner names what
plays; every step acts only on his word (CLAUDE.md rules 17, 23, 29). Background: `docs/guide/SERVE.md`,
`docs/runs/3.0d/server/SERVER.md`, `docs/runs/3.0d/server/PUBLIC_CHECKS.md`.

**It never** touches the public server or `private/`; removes an image or a container (`docker rm`, `docker rmi`, `RM=1`); starts a
container, a build or the checks' game while a training run goes (`STATE.md` "Running") without the owner's word for exactly that:
say the run is going and ask; stops a container `server/start.sh` did not start.

## Start

Inputs from the owner: **the save** (default: the save `STATE.md`'s "Server" row plays, which is `server/start.sh`'s default
`data/runs/duel_gru_3_0d/policy.pt`; say which one you take) and **the map** (default `aerowalk`: the owner, 2026-12-14). Work in the main checkout
(rule: server work for the public server is in the worktree; the play test is here).

1. `STATE.md` "Running": a run going? Then ask the owner before going on (the build and the checks' game load the machine).
2. The image's code committed: `git status --porcelain -- game settings teacher checks runtime server` is empty (start.sh refuses
   otherwise; the image is named after `HEAD`).
3. No container of that name and no held port: `docker ps -a --format "{{.Names}} {{.Status}} {{.Ports}}"`. A stopped one of the
   same name: tell the owner (`docker start <name>` brings it back); pick another `NAME` only on his word.
4. Start: `SAVE=<absolute save> NAME=<name> bash server/start.sh <map>` (default `NAME=qlduel`, port 27970; add `PORT=` beside
   another server). It builds `qlbot:<commit>` if absent, starts the container and waits for `brain ready` and `map file check ...:
   same`. A refusal or `NOT READY`: stop here and report its lines.
5. Checks: `bash server/checks.sh <name>`: (a) on the container's own brain, then (a), (b), (c) on a check game of its image
   (`qlcheck_<time>` on port 27972, about 10 minutes, kept stopped after). One `FAIL` line: report it at once with its output.
6. Tell the owner: `connect 127.0.0.1:<port>` (no password, not listed); stop: `bash server/stop.sh <name>`. The mind view and the
   games site: none in this repository since 2026-12-10 (`WORKLOG.csv` W-112, owner: "fine if it's out for now"); the mind log is
   written to `<data>/mind.jsonl`.
7. Record: in `docs/runs/<run>/server/SERVER.md` (the save's run) the container, image tag, commit, save, map, port, data folder
   and the checks' result lines; a `WORKLOG.csv` row (kind `build`, append with Python's csv writer, `lineterminator='\r\n'`);
   `STATE.md` "Server" row; one commit with explicit `git add` (rule 30).

## Stop

1. `bash server/stop.sh <name>`: refuses a container `server/start.sh` did not start (its label `qlbot2.start`, or the start
   scripts' environment for a container older than the label) or a public one; stops it, kept; says whether an old helper is still
   running (none is started since W-112; an old one ends by itself ten minutes after its container stops). Report its lines.
2. Record: one line in that `SERVER.md`, the `WORKLOG.csv` row's result, `STATE.md` "Server" row; commit (rule 30).
