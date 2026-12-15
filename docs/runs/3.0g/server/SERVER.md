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
