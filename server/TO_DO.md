# The server: to do

## Speed-ups (WORKLOG W-230, W-233)

The image `qlbot:903e68a` went live 2026-12-19 about 0.8 ms a frame slower than the image it replaced (`qlbot:86e12dd`) for 3.0d:
median 7.6 against 6.7 ms timed in one process on the PC at low load; 12.3 to 13.7 against 11.3 to 11.7 ms in check games limited
to one CPU, with frames over 25 ms about equal (0 to 0.3% against 0 to 0.4%). The live server's own trims were all carried, equal to
the bit. The gap is parts main added since 86e12dd that 3.0d runs on every frame. The owner deployed it as it is; these are the ideas
to win it back. Every one keeps every number equal to the bit, proven by a replay of recorded frames and `server/checks.sh` on both
saves, then timed paired against the live image on one CPU.

| Idea | What it does | Measured cost now (ms a frame) | Training runs it too |
|---|---|---|---|
| Compute only what the save reads | Each input group (and each part of the frame that feeds only inputs) made only when the loaded save reads it, as `rows_read` already does for the weapon side. Find, for 3.0d and rg, which of `_sense_split`, `hand_turn`, `_lead`, `_pad_bel_count` and the rest feed inputs the save does not read | `_sense_split` 0.21, `hand_turn` 0.12, `_lead` 0.07, `_pad_bel_count` 0.06 (how much is unread: not yet known) | No (server only, as `rows_read`) |
| The seat dice's hash in C | `SeatDice._u`'s integer hashing moved into libqsim; equal to the bit by construction | `_dice_arr` 0.31 (hashing 0.12 of it), `gumbels` 0.09; saves about 0.2 | Yes: needs its own test and a training replay |
| Sampling the outputs | `draw_outputs` costs 0.18: look for work done for groups or heads whose draw the server does not use | 0.18 | Partly |
| The network | `TorchSeats.frame` 2.68 against 2.30 live: find what grew (new heads, the side part) and whether some is unread on the server | +0.38 | No |
| The inputs | `observe` 2.75 against 2.43 live | +0.32 | Partly |
| MKL strict mode | Main sets `MKL_CBWR=AUTO,STRICT`; off saves about 0.1 ms but is not equal to the bit with training. Not recommended | 0.1 | n/a |
| torch.compile | Owner 12-10: "torch compile later". Untried on this code | unknown | No |

Measurements: the W-230 worker's per-function timing (`fn_old_low.txt`, `fn_new_low.txt`) and paired runs; the server's own
`timing.txt` after the deploy is the number that counts (one core, the public box).

## Stalls at a map change or a version switch, and the box's own work (WORKLOG W-243; SERVER_REVIEW.md)

Done on branch `server-version` (2026-12-19), every played number equal to the bit (tests/server/test_warm_up.py, `server/checks.sh`):

- The brain makes and checks its network trace in its load, on 88 frames of a game of its own that it then throws away
  (`ServerGame.warm_up`; the game is built again from nothing after it), and writes its served file, its gc collect and freeze before
  it says ready. The first frame a person plays runs the checked trace alone.
- The plugin: a map change closes the playing brain at once (one brain process at a time); the frame a new brain is ready plays
  nothing (Bobby stands one frame); the gc settle runs at the plugin's load, a map's load and after a version switch's close, never in a
  played frame; the map file check is the brain's, made in its load and logged by the plugin.
- The walking map's ways table (route, where the field his ways come from is route_o) is read in the load (game/enemy_way.py
  ways_ready): a trip's goal read it at its first use in a frame, 60 to 100 ms once a brain, some seconds into his play.
- timing.txt: the gap between the game's calls of the frame hook (median, p99, max, count over 50 ms) and the brain's own wall and CPU
  time; a "slow frame" log line when a frame or a gap is over 50 ms. The gc figures (the plugin's and the brain's) count the played
  frames' collections only, not the load's own.
- Plugin churn: botctl adds no frame hook on a public server; ladder reloads its board only between games (load time logged:
  3.3 ms at 300 rows, 18 ms at 3,000 rows on one PC core); duelbot reads the game's state once a frame.
- The plugin writes `<data>/live.json` (idle, warmup with a person, a real game); the box's maintenance jobs wait on it through
  `/root/board/live_gate.sh` (private board): nothing during a real game, at most 30 minutes in warmup. The jobs run as systemd timers
  at idle CPU and I/O priority instead of cron, and do nothing when their inputs are unchanged.

Still open:

| Idea | What it does | Why open |
|---|---|---|
| The per-frame player reads | ladder's `players()` and `stats` read every frame for its frag pairs (one Player object a person a frame); could follow the game's own kill events | Not timed on the box; the new timing.txt gap figure shows whether the plugins' frame work matters |
| The items pickled each frame | The static parts of the item list sent once a map instead of every frame | A change to the plugin-brain message; not plainly right without measuring it |
| `docker run --cpu-shares` | The game container's weight against the box's other work | The box's jobs now run at idle weight; look again only if timing.txt's gaps show other work still takes the core |
