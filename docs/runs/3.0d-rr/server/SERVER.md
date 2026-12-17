# ex_3.0_1 (3.0d-rr's end) on the local play-test server

| | |
|---|---|
| Container | `qlduel_ex301b` (port 27970, unlisted, no password), started 2026-12-16 by `server/start.sh` on the owner's word (W-219) |
| Image | `qlbot:5550c95` (commit 5550c95: a save that bans the lightning gun never owns it in his seat on the server) |
| Save | `data/exploiters/ex_3.0_1/policy.pt` (3.0d-rr's end save at run-update 80) |
| Map | aerowalk |
| Data | `data/duellive_ex_3.0_1` |
| Checks | `server/checks.sh qlduel_ex301b`: PASS (a) settings on the container; PASS (a) settings, (b) inputs, (c) a game (5.5 minutes, 0 error lines) on `qlcheck_20261216-194001`: 4 passed, 0 failed |

The first container, `qlduel_ex301` (image `qlbot:701ff51`), let him own the lightning gun after a pickup (the server copied his weapons from
the real game without his save's NO_LG); stopped, kept, before its checks ended, and replaced by `qlduel_ex301b`.
