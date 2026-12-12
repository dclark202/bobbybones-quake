# 3.0e on the local play-test server

Started 2026-12-12 18:30 on the owner's word ("put u80 on a local server"), by the playtest-server skill (`WORKLOG.csv` W-144).

| | |
|---|---|
| Container | `qlduel_30e_u80` |
| Image | `qlbot:170572ee` (commit 170572ee) |
| Save | `data/runs/duel_gru_3_0e/checks/u325/he.pt`: 3.0e after 80 updates (the save its check at update 80 played) |
| Map | bloodrun |
| Connect | `connect 127.0.0.1:27970`, no password, not listed |
| Stop | `bash server/stop.sh qlduel_30e_u80` |

## Checks (`bash server/checks.sh qlduel_30e_u80`): 4 passed, 0 failed

- (a) settings, on the container's own brain and on the check game: 0 differences (62 per-player names, 44 eye values, 15 delay and rule checks; 225 files of the image against the commit, 0 differ).
- (b) inputs replayed in the image: 12,000 frames, 11,016,000 of 11,016,000 inputs equal to the bit; output scores' largest difference 0.
- (c) a game against the game's bot: 5.5 minutes, 13,313 frames, Bobby 11 - 1, error lines 0. Weapon in hand: lg 0.49, pg 0.21, rl 0.19, mg 0.05, sg 0.02, rg 0.02.
- The check container `qlcheck_20261212-123101` is kept stopped; its data in `data/server_checks/20261212-123101`.
