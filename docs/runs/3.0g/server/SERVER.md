# 3.0g: the local play-test server

| | |
|---|---|
| Started | 2026-12-14 19:17 (the owner, W-198: "Put it on a local server I'll play test it in an hour or so") |
| Container | `qlduel`, port 27970, unlisted, no password |
| Image | `qlbot:c2dfa37` (commit c2dfa37) |
| Save | `data/runs/duel_gru_3_0g/snapshots/snap_28847.pt`: the test run's network after update 24 (171-29 against 3.0d's end, W-197) |
| Map | bloodrun |
| Data | `data/duellive_snapshots` |
| Start | brain ready in 2.4 s (918 inputs); map file check bloodrun: same |
| Checks (`server/checks.sh qlduel`) | 4 passed, 0 failed. The check game (`qlcheck_20261214-191800`, 5.5 minutes against the game's bot): 14-0; the brain's time a frame 13.3 to 13.6 ms; 0 errors. Its data: `data/server_checks/20261214-191800`; the check container is kept, stopped |

Connect: `connect 127.0.0.1:27970`. Stop: `bash server/stop.sh qlduel`.

**19:51, the map changed to aerowalk** (the owner: the play test's default map is aerowalk). `qlduel` stopped (`server/stop.sh`,
kept). The same save and image started as container `qlduel_aerowalk`, port 27970: brain ready in 2.2 s, map file check aerowalk:
same. Started from a worktree of an older commit with `IMAGE=qlbot:c2dfa37` given, because the main checkout held uncommitted
build work and `server/start.sh` refuses that. Stop: `bash server/stop.sh qlduel_aerowalk`.

**20:30, one-weapon modes, then stopped.** `!weapon <rockets|lg|rail|off>` (server/plugin/weaponmode.py, W-202) copied into
`qlduel_aerowalk` and loaded by restarting the container (minqlx's pyrestart crashes Python 3.12); the image `qlbot:c2dfa37` does not
hold it. The owner: "it works". Stopped with `bash server/stop.sh qlduel_aerowalk` (kept; helpers: none running).
