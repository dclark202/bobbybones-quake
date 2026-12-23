# ex_3.0_3: the local play test

| | |
|---|---|
| Started | 2026-12-21 19:00, on the owner's word (W-277), beside the run |
| Container | `qlduel_ex303`, port 27970, unlisted, no password |
| Image | `qlbot:a959b9c`, commit a959b9c |
| Save | `data/exploiters/ex_3.0_3/policy_u177.pt` (update 177, mid-run) |
| Map | aerowalk, then toxicity |
| Data | `data/duellive_ex_3.0_3` |
| Checks | `server/checks.sh`: PASS (a) settings on `qlduel_ex303t`, the same image with update 172's save. (b) inputs and (c) a game were not run |

Stopped 2026-12-21 20:15 on the owner's word (kept: `docker start qlduel_ex303` brings it back). The owner: "Nice rocket player. Really good stuff."

## The lag

He could not be played at first: the owner, "It's fine when nothing is happening but when he shoots a rocket it goes nuts". A frame has 25 ms.

| Where the server ran | Frame median | p99 | Over 25 ms |
|---|---|---|---|
| Any core, the run and a 12-game check beside it | not measured: he left before a full minute | | |
| Mostly cores 16 to 19 (slower), the run and its check beside it | 22.0 ms | 51 ms | 41% |
| Cores 16 to 19, most of the minute with the run paused | 24.9 ms | 36 ms | 49% |
| Cores 0 to 7 (fast), the run paused, the last four minutes | 17.3 to 17.6 ms | 24 to 25 ms | 0.1 to 1.0% |
| A test game against the game's own bot, run paused: cores 8 to 11, then 0 to 3 | 21.4, 18.0 ms | 30, 25 ms | 4.2%, 0.8% |

- **The cause:** this player costs 16 to 18 ms a frame on a fast core and 21 to 25 on a slower one; a rocket in the air adds 2 to 3 ms, which takes the
  slower cores past 25. No log or trace is behind it (a replay of 2,000 recorded frames, profiled). Pausing the run did not cure it by itself.
- **Cured on 12-22 by the server's frame trims** (W-230, W-243), merged into `main`: his last save (update 271) on image `qlbot:fa0b8d2`, cores 16 to 19, aerowalk, against
  the game's own bot, nothing training: frame median 13.5 to 17.8 ms, p99 15 to 27 ms, 0 to 2.8% over 25 ms, a minute at a time (the two worst minutes the first
  two). `server/checks.sh`: 3 passed, 0 failed, his inputs and outputs equal to the bit. Beside a run it has not been tried.
