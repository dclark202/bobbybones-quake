# 3.0c's local play-test server (WORKLOG W-053)

> **2026-12-08:** the four check scripts named below (`fresh_ident_30c.py`, `served_settings_30c.py`, `module_values_30c.py`, `srvcheck_30c.py`) were removed from this repository: they read the first repository's tree and ran there. They stay in this repository's git history before the clean-up commit. `Dockerfile.30c`, the recipe of the running server's image (built with the first repository as its context), is kept.

Built 2026-12-07 by an Opus worker on the owner's word ("please put 3.0c up on a local play test server"). Local and unlisted only: no
public deploy, no weights release, no push.

## Joining

| | |
|---|---|
| Connect | `connect 127.0.0.1:27970` in the Quake Live console (no password, not in the server list) |
| Map | Bloodrun at the start; `!map <name>` changes to any of the ten duel maps (bloodrun, aerowalk, lostworld, sinister, furiousheights, battleforged, campgrounds, hektik, toxicity, cure) |
| Bobby | Joins when a person is on the server; the game is the factory duel; a real game starts as any duel does (both ready) |
| His aim | `!aim default` is 3.0c as it trained (the server starts on it); `!aim max` takes away the perception and reaction limits the server can switch off, the hand as trained |
| Mind view, games site | `http://localhost:8765/`, `http://localhost:8766/history/` |
| Stop | `docker stop qlduel_v30c` (kept, not removed; `docker start qlduel_v30c` brings it back) |

Container `qlduel_v30c`, image `qlbot:30c-7971acf`, data folder first repository `data/duellive_v30c` (policy files, the games' logs).

## What was built

- The network: first repository `data/sim_runs/duel_gru_3_0c/keep/policy_end_30c.pt`, exported by `sim/export_duel.py` (list 30c, 907
  of the simulator's 1,248 inputs, taken by name; movement network `legs_30a.npz`, as in training).
- `tools/aim2_levels.py --aim10` (`tools/run/local_server.sh AIM10=1`): the default file is the save's own settings and delays, no table
  written over them (rule 10).
- The simulator's `fresh_hands` (first repository `sim/duel_env.py`): the reset of a new life's hands, called by `_fresh` and by the
  plugin's `fresh_life` at his respawn. Before, the plugin had its own copy that left out the weapon keys' hold (a 3.0c finger input) and
  the turn direction.
- The plugin's `DUEL_OBSDUMP` also writes `chk_dump.npy` (his eye, facing, view cone and own projectiles in flight).
- The image: `Dockerfile.30c` here (the 3.0b image with the simulator, plugins and tools of commit 7971acf copied over it, built offline).
- First repository commit 7971acf.

## The checks

| Check | Script | Result |
|---|---|---|
| `fresh_hands` plays as 3.0c's code (47f2017) | `fresh_ident_30c.py` | 2,000-frame replays under 3.0c's whole command, bloodrun and campgrounds: identical on every frame (1,248 inputs, pay, state); `_fresh` on scrambled hands: one state hash in both trees, 19 of 19 hand arrays reset, the weapon keys' hold 4 |
| The served file's settings | `served_settings_30c.py` | 154 settings against the command and PLAYED.md's end values: 0 differences; react 100 / notice 175 ms; TURN_MID_G 1.0; the dead tokens' gate -30; the default file is the export plus AIM_NAME |
| The module as the plugin loads it, inside the image | `module_values_30c.py` | 25 values of aim_1.0, the eyes, the fingers, the two repairs and 3.0b's game: all as trained |
| A real game on the server (Bobby against the game's Nightmare bot, bloodrun, 6.6 minutes, 14-2 to Bobby; 12,000 frames recorded) | `srvcheck_30c.py` | the finger inputs: 0 of 84,000 values outside 0 / 0.25 / 0.5 / 0.75, 0 steps that neither count down nor mark an action, every finger free on the first frame of each life (3 of 3); the fire button: 181 changes, none under 4 frames apart (5 clicks a second at most), the fire finger's column 0.75 on all 181; own projectiles: 354 given, all in his view cone within 1,500 units; not given: 24 out of the cone, 14 behind a wall, 121 behind two nearer ones, 0 in sight and left out |

Not checked frame by frame on the server: the dodge's "enemy as he sees him" (DODGE_SEEN). The server's module has it on with SENSE_MINOR
(`module_values_30c.py`) and the plugin's observe() runs the simulator's own `_dodge` with the server's sighting and facing error; its
columns were not recomputed from a recording.

Kept differences from training, older than 3.0c: `DEVIATIONS.md` row 1.
