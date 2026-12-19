# ex_3.0_2: the local play test

| | |
|---|---|
| Started | 2026-12-19 18:06, on the owner's word (W-228) |
| Container | `qlduel_ex302`, port 27970, unlisted, no password |
| Image | `qlbot:abae778`, commit abae778 |
| Save | `data/exploiters/ex_3.0_2/policy_u260.pt` (update 260, the run's end; 117-83 against 3.0d's end) |
| Map | aerowalk |
| Data | `data/duellive_ex_3.0_2` |
| Checks | `server/checks.sh qlduel_ex302`: PASS (a) settings on the container; PASS (a) settings, (b) inputs (11,016,000 of 11,016,000 equal), (c) a game (5.5 minutes against Sarge, 17-4, rail in hand 94%, 0 error lines) on `qlcheck_20261219-120631`: 4 passed, 0 failed |

Stop: `bash server/stop.sh qlduel_ex302`.

Stopped 2026-12-19 on the owner's word (kept: `docker start qlduel_ex302` brings it back). The owner: "the exploiter WORKS and he's quite the sharpshooter"; campgrounds' weapon route still looks strange to him.
